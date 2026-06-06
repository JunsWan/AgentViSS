from __future__ import annotations
from typing import List, Optional, Dict, Any
from pathlib import Path
import time
import torch

from PIL import Image
from transformers import MllamaForConditionalGeneration, AutoProcessor


def safe_parse_json(text: str):
    if not text:
        return None

    think_end = text.rfind("</think>")
    if think_end == -1:
        start = text.find("{")
    else:
        start = text.find("{", think_end)

    if start == -1:
        print("[ERROR] JSON start not found")
        return None

    end = text.rfind("}")
    if end == -1 or end < start:
        print("[ERROR] JSON end not found")
        return None

    return text[start:end + 1].strip()


class LlamaVisionHF:
    def __init__(
        self,
        model_path: str,
        max_retries: int = 2,
        retry_sleep: float = 1.0,
        default_max_tokens: int = 10000,
        default_temperature: float = 0.8,
        default_seed: Optional[int] = None,
        torch_dtype: str = "bfloat16",
        device_map: str = "auto",
    ):
        self.model_path = model_path
        self.max_retries = max_retries
        self.retry_sleep = retry_sleep
        self.default_max_tokens = default_max_tokens
        self.default_temperature = default_temperature
        self.default_seed = default_seed

        dtype = torch.bfloat16 if torch_dtype == "bfloat16" else torch.float16

        self.model = MllamaForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map=device_map,
        )
        self.processor = AutoProcessor.from_pretrained(model_path)

        print(f"[{model_path}] Llama Vision HF loaded successfully.")

    @staticmethod
    def _ensure_paths_exist(images: List[str]) -> List[str]:
        out = []
        for p in images:
            ap = Path(p).expanduser().resolve()
            if not ap.exists():
                raise FileNotFoundError(ap)
            out.append(str(ap))
        return out

    def _build_messages(
        self,
        system_prompt: str,
        user_text: str,
        image_paths: List[str],
    ):
        # Llama 3.2 Vision does not support a separate system role, so merge it into user text.
        merged_text = f"{system_prompt}\n\n{user_text}" if system_prompt else user_text

        content = []
        for _ in image_paths:
            content.append({"type": "image"})
        content.append({"type": "text", "text": merged_text})

        return [{"role": "user", "content": content}]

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
        del model, response_schema, resized_height, resized_width

        images = self._ensure_paths_exist(images or [])
        pil_images = [Image.open(p).convert("RGB") for p in images]
        messages = self._build_messages(system_prompt, text, images)

        gen_max = max_tokens or self.default_max_tokens
        temperature = self.default_temperature if temp is None else temp
        do_sample = temperature > 0

        s = self.default_seed if seed is None else seed
        if s is not None:
            torch.manual_seed(int(s))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(s))

        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                input_text = self.processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                )

                inputs = self.processor(
                    images=pil_images if pil_images else None,
                    text=input_text,
                    add_special_tokens=False,
                    return_tensors="pt",
                ).to(self.model.device)

                with torch.no_grad():
                    output = self.model.generate(
                        **inputs,
                        max_new_tokens=gen_max,
                        do_sample=do_sample,
                        temperature=temperature if do_sample else None,
                        top_p=0.9 if do_sample else None,
                    )

                prompt_len = inputs["input_ids"].shape[-1]
                new_tokens = output[:, prompt_len:]
                raw_text = self.processor.decode(
                    new_tokens[0],
                    skip_special_tokens=True,
                ).strip()

                if not raw_text:
                    raise RuntimeError("Llama Vision HF returned empty text")

                return safe_parse_json(raw_text)

            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(self.retry_sleep)
                else:
                    raise RuntimeError("LlamaVisionHF call failed") from last_err
