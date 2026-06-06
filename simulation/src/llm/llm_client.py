from __future__ import annotations

import base64
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI
from PIL import Image

from src.configs.configs import API_CONFIG_1, DEFAULT_MODEL
from src.utils.json_utils import safe_parse_json


class LLMClient:
    """
    Unified OpenAI-compatible multimodal client.

    Behavior:
    - OpenAI-compatible models: use `response_format` and `reasoning_effort`
    - Claude models on Anthropic's OpenAI compatibility endpoint:
      avoid unsupported schema controls and fall back to prompt + post-parse
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_retries: int = 2,
        retry_sleep: float = 1.0,
        default_max_tokens: int = 6000,
        default_temperature: float = 0.4,
        default_seed: Optional[int] = None,
        api_config: Dict[str, Any] = API_CONFIG_1,
    ):
        self.model = model
        self.max_retries = max_retries
        self.retry_sleep = retry_sleep
        self.default_max_tokens = default_max_tokens
        self.default_temperature = default_temperature
        self.default_seed = default_seed
        self.client = OpenAI(
            api_key=api_config["key"],
            base_url=api_config["url"],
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

    @staticmethod
    def _is_claude_model(model_name: str) -> bool:
        return "claude" in model_name.lower()

    @staticmethod
    def _build_content(
        images: List[str],
        text: str,
        resized_height: int,
        resized_width: int,
        image_detail: Optional[str],
    ) -> List[Dict[str, Any]]:
        content: List[Dict[str, Any]] = [{"type": "text", "text": text}]

        for p in images:
            ap = Path(p).expanduser().resolve()
            if not ap.exists():
                raise FileNotFoundError(ap)

            data_url = LLMClient._encode_image_base64_resized(
                ap,
                resized_height=resized_height,
                resized_width=resized_width,
            )

            image_payload: Any = data_url
            if image_detail is not None:
                image_payload = {"url": data_url, "detail": image_detail}

            content.append({"type": "image_url", "image_url": image_payload})

        return content

    @staticmethod
    def _build_claude_schema_prompt(response_schema: Dict[str, Any]) -> str:
        if response_schema.get("type") != "json_schema":
            return ""

        json_schema = response_schema.get("json_schema", {})
        schema_body = json_schema.get("schema", {})
        properties = schema_body.get("properties", {})
        required = schema_body.get("required", [])

        lines: List[str] = [
            "Return exactly one valid JSON object.",
            "Do not include markdown fences, comments, or explanatory text.",
        ]

        if required:
            lines.append("Required keys: " + ", ".join(required))

        if properties:
            lines.append("JSON shape:")
            lines.append("{")
            for key, spec in properties.items():
                json_type = spec.get("type", "any")
                enum_values = spec.get("enum")
                description = spec.get("description")

                field_line = f'  "{key}": {json_type}'
                if enum_values:
                    field_line += f" (one of: {', '.join(map(str, enum_values))})"
                if description:
                    field_line += f" - {description}"
                lines.append(field_line)
            lines.append("}")

        return "\n".join(lines)

    def __call__(
        self,
        system_prompt: str,
        text: str,
        images: Optional[List[str]] = None,
        *,
        response_schema: Optional[Dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
        temp: Optional[float] = None,
        seed: Optional[int] = None,
        reasoning_effort: Optional[str] = "high",
        model: Optional[str] = None,
        resized_height: int = 448,
        resized_width: int = 448,
        image_detail: Optional[str] = "high",
        use_thinking: bool = False,
        budget_tokens: Optional[int] = None,
    ) -> str:
        images = images or []
        selected_model = model or self.model
        effective_max_tokens = max_tokens or self.default_max_tokens

        if image_detail is not None and image_detail not in {"low", "high", "auto"}:
            raise ValueError("image_detail must be one of: 'low', 'high', 'auto', or None")

        if reasoning_effort is not None and reasoning_effort not in {"low", "medium", "high"}:
            raise ValueError("reasoning_effort must be one of: 'low', 'medium', 'high', or None")

        if budget_tokens is not None:
            if budget_tokens < 1024:
                raise ValueError("budget_tokens must be at least 1024")
            if budget_tokens >= effective_max_tokens:
                raise ValueError("budget_tokens must be less than max_tokens")

        content = self._build_content(
            images=images,
            text=text,
            resized_height=resized_height,
            resized_width=resized_width,
            image_detail=image_detail,
        )

        is_claude = self._is_claude_model(selected_model)
        final_system_prompt = system_prompt

        if is_claude and response_schema is not None:
            schema_prompt = self._build_claude_schema_prompt(response_schema)
            final_system_prompt = (
                system_prompt.rstrip()
                + "\n\n"
                + schema_prompt
            )

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                request_kwargs: Dict[str, Any] = {
                    "model": selected_model,
                    "messages": [
                        {"role": "system", "content": final_system_prompt},
                        {"role": "user", "content": content},
                    ],
                    "max_tokens": effective_max_tokens,
                    "temperature": temp if temp is not None else self.default_temperature,
                }

                if not is_claude:
                    request_kwargs["seed"] = seed if seed is not None else self.default_seed
                    request_kwargs["response_format"] = response_schema
                    if reasoning_effort is not None:
                        request_kwargs["reasoning_effort"] = reasoning_effort
                else:
                    extra_body: Dict[str, Any] = {}
                    if use_thinking:
                        if budget_tokens is not None:
                            extra_body["thinking"] = {
                                "type": "enabled",
                                "budget_tokens": budget_tokens,
                            }
                        else:
                            extra_body["thinking"] = {"type": "adaptive"}

                    if extra_body:
                        request_kwargs["extra_body"] = extra_body

                resp = self.client.chat.completions.create(**request_kwargs)
                content_out = resp.choices[0].message.content
                if content_out is None:
                    raise RuntimeError("LLM returned empty content")

                if response_schema is not None:
                    parsed_json = safe_parse_json(content_out)
                    if parsed_json is None:
                        raise RuntimeError("LLM returned schema response but no valid JSON was found")
                    return parsed_json

                return content_out

            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(self.retry_sleep)
                else:
                    raise RuntimeError("LLM call failed") from last_err
