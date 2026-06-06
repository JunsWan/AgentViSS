from __future__ import annotations
from typing import List, Optional, Dict, Any
from pathlib import Path
import time

import torch
from PIL import Image

from vllm import LLM, SamplingParams
from src.utils.json_utils import safe_parse_json


class InternVllm:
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
    ):
        self.model_path = model_path
        self.default_max_tokens = default_max_tokens
        self.max_retries = max_retries
        self.retry_sleep = retry_sleep
        self.align_to = align_to
        self.keep_aspect = keep_aspect

        gpu_count = torch.cuda.device_count()
        print(f"[InternVL_VLLM] Visible GPUs: {gpu_count}")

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

    # -----------------------------
    # helpers
    # -----------------------------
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
        """
        Align to align_to for interface compatibility.
        InternVL vLLM does not require this step, but it keeps input sizes stable.
        """
        if self.align_to is None or self.align_to <= 1:
            return h, w
        a = int(self.align_to)
        h2 = max(a, round(h / a) * a)
        w2 = max(a, round(w / a) * a)
        return h2, w2

    def _load_and_resize(self, p: str, target_h: int, target_w: int) -> Image.Image:
        """
        Match the Qwen resizing behavior:
        - keep_aspect=True  -> proportional scaling plus black padding
        - keep_aspect=False -> direct resize/stretch
        """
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

    def _build_prompt(
        self,
        system_prompt: str,
        user_text: str,
        num_images: int,
    ) -> str:
        if num_images <= 0:
            image_prefix = ""
        elif num_images == 1:
            image_prefix = "<image>\n"
        else:
            image_prefix = "".join(
                [f"Image-{i+1}: <image>\n" for i in range(num_images)]
            )

        if system_prompt:
            return (
                f"[System]\n{system_prompt}\n\n"
                f"[User]\n{image_prefix}{user_text}\n\n"
                f"[Assistant]\n"
            )
        else:
            return f"{image_prefix}{user_text}"

    def _prepare_vllm_input(
        self,
        system_prompt: str,
        user_text: str,
        image_paths: List[str],
        resized_height: int,
        resized_width: int,
    ) -> Dict[str, Any]:
        pil_images: List[Image.Image] = []
        for p in image_paths:
            pil_images.append(self._load_and_resize(p, resized_height, resized_width))

        prompt = self._build_prompt(
            system_prompt=system_prompt,
            user_text=user_text,
            num_images=len(pil_images),
        )

        mm_data: Dict[str, Any] = {}
        if pil_images:
            # vLLM multimodal input supports PIL.Image or list[PIL.Image] directly.
            mm_data["image"] = pil_images

        return {
            "prompt": prompt,
            "multi_modal_data": mm_data,
        }

    # -----------------------------
    # main call
    # -----------------------------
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
        # Keep these parameters only for interface compatibility.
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
                vllm_inp = self._prepare_vllm_input(
                    system_prompt=system_prompt,
                    user_text=text,
                    image_paths=images,
                    resized_height=resized_height,
                    resized_width=resized_width,
                )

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
                    raise RuntimeError("VLLM call failed") from last_err
