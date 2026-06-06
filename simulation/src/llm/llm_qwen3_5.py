from __future__ import annotations
from typing import List, Optional, Dict, Any
from pathlib import Path
import time

import torch
from PIL import Image

from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from qwen_vl_utils import process_vision_info
from src.utils.json_utils import safe_parse_json


class Qwen35Vllm:
    def __init__(
        self,
        model_path: str,
        gpu_memory_utilization: float = 0.72,
        max_model_len: int = 10000,
        max_num_seqs: int = 1,
        dtype: str = "auto",
        temperature: float = 0.8,
        top_p: float = 0.9,
        default_max_tokens: int = 10000,
        max_retries: int = 2,
        retry_sleep: float = 1.0,
        align_to: int = 32,
        keep_aspect: bool = True,
        enable_thinking: bool = False,
    ):
        self.model_path = model_path
        self.default_max_tokens = default_max_tokens
        self.max_retries = max_retries
        self.retry_sleep = retry_sleep
        self.align_to = align_to
        self.keep_aspect = keep_aspect
        self.enable_thinking = enable_thinking

        self.processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
        )

        gpu_count = torch.cuda.device_count()
        print(f"[Qwen3.5_VLLM] Visible GPUs: {gpu_count}")

        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=max(gpu_count, 1),
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            dtype=dtype,
            trust_remote_code=True,
        )

        self.default_sampling = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=default_max_tokens,
        )

        print(f"[{model_path}] Model loaded successfully.")

    @staticmethod
    def _ensure_paths_exist(images: List[str]) -> List[str]:
        out = []
        for p in images:
            ap = Path(p).expanduser().resolve()
            if not ap.exists():
                raise FileNotFoundError(ap)
            out.append(str(ap))
        return out

    def _align_hw(self, h: int, w: int) -> tuple[int, int]:
        if self.align_to is None or self.align_to <= 1:
            return h, w
        a = int(self.align_to)
        h2 = max(a, (h // a) * a)
        w2 = max(a, (w // a) * a)
        return h2, w2

    def _load_and_resize(self, p: str, target_h: int, target_w: int) -> Image.Image:
        target_h, target_w = self._align_hw(int(target_h), int(target_w))
        img = Image.open(p).convert("RGB")

        if not self.keep_aspect:
            return img.resize((target_w, target_h), Image.Resampling.LANCZOS)

        img_copy = img.copy()
        img_copy.thumbnail((target_w, target_h), Image.Resampling.LANCZOS)

        canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
        w, h = img_copy.size
        offset = ((target_w - w) // 2, (target_h - h) // 2)
        canvas.paste(img_copy, offset)
        return canvas

    def _build_messages(
        self,
        system_prompt: str,
        user_text: str,
        image_paths: List[str],
        resized_height: int,
        resized_width: int,
    ) -> List[Dict[str, Any]]:
        user_content: List[Dict[str, Any]] = []

        for idx, p in enumerate(image_paths, start=1):
            img = self._load_and_resize(p, resized_height, resized_width)
            user_content.append(
                {
                    "type": "image",
                    "image": img,
                    "name": f"image_{idx}.jpg",
                }
            )

        user_content.append({"type": "text", "text": user_text})

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    def _count_special(self, token_str: str, ids: List[int], prompt: str) -> int:
        try:
            tid = self.processor.tokenizer(
                token_str,
                add_special_tokens=False,
            )["input_ids"]
            if isinstance(tid, list) and len(tid) == 1:
                tid = tid[0]
                return sum(1 for x in ids if x == tid)
        except Exception:
            pass
        return prompt.count(token_str)

    def _prepare_vllm_input(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )

        tok = self.processor.tokenizer(
            prompt,
            add_special_tokens=False,
            return_tensors=None,
        )
        input_ids = tok["input_ids"]
        prompt_tokens = len(input_ids)

        user_content = None
        for m in messages:
            if m.get("role") == "user":
                user_content = m.get("content", [])
                break

        pil_images: List[Image.Image] = []
        if isinstance(user_content, list):
            for c in user_content:
                if isinstance(c, dict) and c.get("type") == "image":
                    img = c.get("image", None)
                    if img is not None:
                        pil_images.append(img)

        vision_tokens_img = 0
        image_grid_thw = None
        pixel_values_shape = None

        if len(pil_images) > 0:
            mm_inputs = self.processor(
                text=[prompt],
                images=pil_images,
                return_tensors="pt",
                add_special_tokens=False,
            )
            image_grid_thw = mm_inputs.get("image_grid_thw", None)
            if image_grid_thw is not None:
                vision_tokens_img = int(
                    (image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]).sum().item()
                )

            pv = mm_inputs.get("pixel_values", None)
            if pv is not None:
                pixel_values_shape = tuple(pv.shape)

        image_pad_cnt = self._count_special("<|image_pad|>", input_ids, prompt)
        video_pad_cnt = self._count_special("<|video_pad|>", input_ids, prompt)

        nonvision_prompt_tokens = prompt_tokens - image_pad_cnt - video_pad_cnt
        total_effective_tokens = nonvision_prompt_tokens + vision_tokens_img

        print(
            f"[TokenCount-Accurate]\n"
            f"  prompt_tokens(raw)      = {prompt_tokens}\n"
            f"  image_pad_cnt           = {image_pad_cnt}\n"
            f"  video_pad_cnt           = {video_pad_cnt}\n"
            f"  nonvision_prompt_tokens = {nonvision_prompt_tokens}\n"
            f"  vision_tokens(image)    = {vision_tokens_img}\n"
            f"  total_effective_tokens  = {total_effective_tokens}\n"
            f"  num_images              = {len(pil_images)}\n"
            f"  image_grid_thw          = {image_grid_thw.tolist() if isinstance(image_grid_thw, torch.Tensor) else image_grid_thw}\n"
            f"  pixel_values_shape      = {pixel_values_shape}\n"
        )

        image_inputs, video_inputs, mm_kwargs = process_vision_info(
            messages,
            image_patch_size=self.processor.image_processor.patch_size,
            return_video_kwargs=True,
            return_video_metadata=False,
        )

        mm_data: Dict[str, Any] = {}
        if image_inputs is not None:
            mm_data["image"] = image_inputs
        if video_inputs is not None:
            mm_data["video"] = video_inputs

        return {
            "prompt": prompt,
            "multi_modal_data": mm_data,
            "mm_processor_kwargs": mm_kwargs,
        }

    def __call__(
        self,
        system_prompt: str,
        text: str,
        images: Optional[List[str]] = None,
        max_tokens: Optional[int] = None,
        temp: Optional[float] = None,
        seed: Optional[int] = None,
        model: Optional[str] = None,
        response_schema: Optional[Dict] = None,
        resized_height: int = 448,
        resized_width: int = 896,
    ):
        del model, response_schema

        images = self._ensure_paths_exist(images or [])

        sampling = SamplingParams(
            temperature=self.default_sampling.temperature if temp is None else temp,
            top_p=self.default_sampling.top_p,
            max_tokens=self.default_max_tokens if max_tokens is None else max_tokens,
            seed=seed,
        )

        if seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                messages = self._build_messages(
                    system_prompt=system_prompt,
                    user_text=text,
                    image_paths=images,
                    resized_height=resized_height,
                    resized_width=resized_width,
                )

                vllm_inp = self._prepare_vllm_input(messages)

                outs = self.llm.generate([vllm_inp], sampling_params=sampling)
                if not outs or not outs[0].outputs:
                    raise RuntimeError("vLLM returned empty outputs")

                raw_text = (outs[0].outputs[0].text or "").strip()
                if not raw_text:
                    raise RuntimeError("vLLM returned empty text")

                return safe_parse_json(raw_text)

            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(self.retry_sleep)
                else:
                    raise RuntimeError("Qwen3.5 vLLM call failed") from last_err
