from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import time

import torch
from PIL import Image
from transformers import AutoProcessor, Glm46VForConditionalGeneration

from src.utils.json_utils import safe_parse_json


class GLM46VClient:
    def __init__(
        self,
        model_path: str,
        dtype: str = "auto",
        default_max_tokens: int = 10000,
        temperature: float = 0.8,
        top_p: float = 0.9,
        max_retries: int = 2,
        retry_sleep: float = 1.0,
        align_to: int = 32,
        keep_aspect: bool = True,
        device_map: str = "auto",
    ):
        self.model_path = model_path
        self.default_max_tokens = default_max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.max_retries = max_retries
        self.retry_sleep = retry_sleep
        self.align_to = align_to
        self.keep_aspect = keep_aspect
        self.torch_dtype = self._resolve_dtype(dtype)

        self.processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
        )
        self.model = Glm46VForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=self.torch_dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
        self.model.eval()
        self.input_device = self._resolve_input_device()

        print(f"[{model_path}] Model loaded successfully.")

    @staticmethod
    def _resolve_dtype(dtype: str):
        if dtype == "auto":
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                return torch.bfloat16
            if torch.cuda.is_available():
                return torch.float16
            return torch.float32
        if dtype in ["float16", "fp16"]:
            return torch.float16
        if dtype in ["bfloat16", "bf16"]:
            return torch.bfloat16
        if dtype in ["float32", "fp32"]:
            return torch.float32
        return dtype

    @staticmethod
    def _ensure_paths_exist(images: List[str]) -> List[str]:
        out = []
        for image_path in images:
            abs_path = Path(image_path).expanduser().resolve()
            if not abs_path.exists():
                raise FileNotFoundError(abs_path)
            out.append(str(abs_path))
        return out

    def _resolve_input_device(self) -> torch.device:
        hf_device_map = getattr(self.model, "hf_device_map", None)
        if isinstance(hf_device_map, dict):
            for device in hf_device_map.values():
                if isinstance(device, str) and device not in ["cpu", "disk"]:
                    return torch.device(device)
        model_device = getattr(self.model, "device", None)
        if model_device is not None:
            return model_device
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _align_hw(self, height: int, width: int) -> tuple[int, int]:
        if self.align_to is None or self.align_to <= 1:
            return height, width
        align_to = int(self.align_to)
        aligned_h = max(align_to, (height // align_to) * align_to)
        aligned_w = max(align_to, (width // align_to) * align_to)
        return aligned_h, aligned_w

    def _load_and_resize(self, image_path: str, target_h: int, target_w: int) -> Image.Image:
        target_h, target_w = self._align_hw(int(target_h), int(target_w))
        image = Image.open(image_path).convert("RGB")

        if not self.keep_aspect:
            return image.resize((target_w, target_h), Image.Resampling.LANCZOS)

        image_copy = image.copy()
        image_copy.thumbnail((target_w, target_h), Image.Resampling.LANCZOS)

        canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
        width, height = image_copy.size
        offset = ((target_w - width) // 2, (target_h - height) // 2)
        canvas.paste(image_copy, offset)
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

        for image_path in image_paths:
            user_content.append(
                {
                    "type": "image",
                    "image": self._load_and_resize(
                        image_path,
                        resized_height,
                        resized_width,
                    ),
                }
            )

        user_content.append({"type": "text", "text": user_text})

        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_content})
        return messages

    def _prepare_inputs(self, messages: List[Dict[str, Any]]) -> tuple[Dict[str, Any], int]:
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        )

        prompt_length = int(inputs["input_ids"].shape[-1])
        prepared_inputs: Dict[str, Any] = {}
        for key, value in inputs.items():
            if isinstance(value, torch.Tensor):
                prepared_inputs[key] = value.to(self.input_device)
            else:
                prepared_inputs[key] = value

        pixel_values = prepared_inputs.get("pixel_values")
        image_grid_thw = prepared_inputs.get("image_grid_thw")
        print(
            f"[TokenCount-GLM46V]\n"
            f"  prompt_tokens          = {prompt_length}\n"
            f"  pixel_values_shape     = {tuple(pixel_values.shape) if isinstance(pixel_values, torch.Tensor) else None}\n"
            f"  image_grid_thw         = {image_grid_thw.tolist() if isinstance(image_grid_thw, torch.Tensor) else image_grid_thw}\n"
        )

        return prepared_inputs, prompt_length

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
        current_temp = self.temperature if temp is None else temp
        max_new_tokens = self.default_max_tokens if max_tokens is None else max_tokens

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
                inputs, prompt_length = self._prepare_inputs(messages)
                generate_kwargs = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": current_temp > 0,
                }
                if current_temp > 0:
                    generate_kwargs["temperature"] = current_temp
                    generate_kwargs["top_p"] = self.top_p

                with torch.inference_mode():
                    output_ids = self.model.generate(
                        **inputs,
                        **generate_kwargs,
                    )

                generated_ids = output_ids[:, prompt_length:]
                raw_text = self.processor.batch_decode(
                    generated_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0].strip()

                if not raw_text:
                    raise RuntimeError("GLM-4.6V returned empty text")

                return safe_parse_json(raw_text)

            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_sleep)
                else:
                    raise RuntimeError("GLM-4.6V call failed") from last_err
