from __future__ import annotations
from typing import List, Optional, Dict, Any
from pathlib import Path
import time
import base64
from io import BytesIO

from PIL import Image
from openai import OpenAI

from src.configs.configs import API_CONFIG_1, DEFAULT_MODEL
from src.utils.json_utils import safe_parse_json


class ClaudeClient:
    """
    OpenAI-SDK-based Claude client (Anthropic OpenAI compatibility endpoint).

    Important:
    1. Use model like: claude-sonnet-4-6
    2. `reasoning_effort` is NOT supported here; use `output_config.effort`
    3. `response_format` is ignored by Anthropic's OpenAI compatibility layer
    4. `thinking` can be passed via `extra_body`
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        max_retries: int = 2,
        retry_sleep: float = 1.0,
        default_max_tokens: int = 6000,
        default_temperature: float = 0.4,
        api_config: Dict = API_CONFIG_1,
    ):
        self.model = model
        self.max_retries = max_retries
        self.retry_sleep = retry_sleep
        self.default_max_tokens = default_max_tokens
        self.default_temperature = default_temperature

        self.client = OpenAI(
            api_key=api_config["key"],
            base_url=api_config.get("url", ""),
        )

        print(f"[{model}] Model loaded successfully.")

    @staticmethod
    def _encode_image_base64_resized(path: Path, resized_height: int, resized_width: int) -> str:
        img = Image.open(path).convert("RGB")
        img = img.resize((int(resized_width), int(resized_height)), Image.Resampling.LANCZOS)

        buf = BytesIO()
        img.save(buf, format="JPEG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64}"

    def __call__(
        self,
        system_prompt: str,
        text: str,
        images: Optional[List[str]] = None,
        *,
        max_tokens: Optional[int] = None,
        temp: Optional[float] = None,
        model: Optional[str] = None,
        resized_height: int = 448,
        resized_width: int = 448,
        image_detail: Optional[str] = None,
        effort: Optional[str] = "high",   # low / medium / high
        use_thinking: bool = True,
        budget_tokens: Optional[int] = None,
        response_schema: Optional[Dict[str, Any]] = None,
    ) -> str:
        images = images or []

        if image_detail is not None and image_detail not in {"low", "high", "auto"}:
            raise ValueError("image_detail must be one of: 'low', 'high', 'auto', or None")

        if effort is not None and effort not in {"low", "medium", "high"}:
            raise ValueError("effort must be one of: 'low', 'medium', 'high', or None")

        content: List[Dict[str, Any]] = [{"type": "text", "text": text}]

        for p in images:
            ap = Path(p).expanduser().resolve()
            if not ap.exists():
                raise FileNotFoundError(ap)

            data_url = self._encode_image_base64_resized(
                ap, resized_height=resized_height, resized_width=resized_width
            )

            image_payload: Any = data_url
            if image_detail is not None:
                image_payload = {
                    "url": data_url,
                    "detail": image_detail,
                }

            content.append({
                "type": "image_url",
                "image_url": image_payload
            })


        extra_body: Dict[str, Any] = {}

        if effort is not None:
            extra_body["output_config"] = {"effort": effort}

        if use_thinking:
            if budget_tokens is not None:
                # Legacy extended-thinking mode; adaptive mode plus effort is preferred.
                extra_body["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": budget_tokens,
                }
            else:
                # Recommended Claude 4.6 mode.
                extra_body["thinking"] = {
                    "type": "adaptive",
                }

        # The compatibility layer ignores response_format, so use prompt constraints
        # plus post-processing instead.
        if response_schema is not None:
            system_prompt = (
                system_prompt.rstrip()
                + "\n\nRespond with valid JSON only. Do not include any extra explanation."
            )

        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                request_kwargs: Dict[str, Any] = {
                    "model": model or self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": content},
                    ],
                    "max_tokens": max_tokens or self.default_max_tokens,
                    "temperature": temp if temp is not None else self.default_temperature,
                }

                if extra_body:
                    request_kwargs["extra_body"] = extra_body

                resp = self.client.chat.completions.create(**request_kwargs)

                content_out = resp.choices[0].message.content
                if content_out is None:
                    raise RuntimeError("LLM returned empty content")

                if response_schema is not None:
                    parsed_json = safe_parse_json(content_out)
                    if parsed_json is None:
                        raise RuntimeError("Claude returned non-JSON content")
                    return parsed_json

                return content_out

            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(self.retry_sleep)
                else:
                    raise RuntimeError("LLM call failed") from last_err
