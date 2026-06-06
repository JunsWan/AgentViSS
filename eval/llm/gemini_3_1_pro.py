from pathlib import Path
import json
import mimetypes
import os
from typing import List, Optional


def load_model_config(
    config_file: str | Path,
    model_name: str
) -> dict:
    config_path = Path(config_file)
    all_configs = json.loads(config_path.read_text(encoding="utf-8"))

    if model_name not in all_configs:
        raise KeyError(f"Model config '{model_name}' not found")

    return all_configs[model_name]


def normalize_base_url(base_url: Optional[str]) -> Optional[str]:
    if not base_url:
        return None

    normalized = base_url.rstrip("/")
    for suffix in ("/v1beta", "/v1alpha", "/v1"):
        if normalized.endswith(suffix):
            normalized = normalized[:-len(suffix)]
            break

    return normalized.rstrip("/") or None


class Gemini31ProDeployer:

    def __init__(self, config_file: str | Path):
        cfg = load_model_config(config_file, "gemini-3.1-pro-preview")

        self.model = cfg.get("model", "gemini-3.1-pro-preview")
        self.temperature = cfg.get("temperature", 0.0)
        self.max_tokens = cfg.get("max_tokens", 8192)
        self.thinking_level = cfg.get("thinking_level")
        self.include_thoughts = cfg.get("include_thoughts")
        self.response_mime_type = cfg.get(
            "response_mime_type",
            "application/json",
        )
        self.response_json_schema = cfg.get("response_json_schema")

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ImportError(
                "The 'google-genai' package is required for Gemini official SDK calls. "
                "Install it with: pip install google-genai"
            ) from exc

        self.types = types

        client_kwargs = {
            "api_key": cfg.get("api_key") or os.getenv("GEMINI_API_KEY", ""),
        }

        base_url = normalize_base_url(
            cfg.get("base_url") or os.getenv("GEMINI_BASE_URL", "")
        )
        api_version = cfg.get("api_version", "v1beta")
        if base_url or api_version:
            http_options_kwargs = {}
            if base_url:
                http_options_kwargs["base_url"] = base_url
            if api_version:
                http_options_kwargs["api_version"] = api_version
            client_kwargs["http_options"] = types.HttpOptions(
                **http_options_kwargs
            )

        self.client = genai.Client(**client_kwargs)

    @staticmethod
    def _read_bytes(path: Path) -> bytes:
        with open(path, "rb") as f:
            return f.read()

    @staticmethod
    def _guess_mime_type(path: Path) -> str:
        mime_type, _ = mimetypes.guess_type(str(path))
        if not mime_type:
            raise ValueError(f"Unsupported image format: {path.suffix}")
        return mime_type

    def _build_contents(
        self,
        user_prompt: str,
        images: Optional[List[str]] = None
    ) -> list:
        parts = [self.types.Part.from_text(text=user_prompt)]

        if images:
            for img in images:
                try:
                    image_path = Path(img)
                    parts.append(
                        self.types.Part.from_bytes(
                            data=self._read_bytes(image_path),
                            mime_type=self._guess_mime_type(image_path),
                        )
                    )
                except Exception as e:
                    print(f"[WARN] Image load failed: {img} - {e}")

        return [
            self.types.Content(
                role="user",
                parts=parts,
            )
        ]

    @staticmethod
    def _extract_text(response) -> str:
        direct_text = getattr(response, "text", None)
        if isinstance(direct_text, str) and direct_text.strip():
            return direct_text.strip()

        text_chunks = []
        for candidate in getattr(response, "candidates", []) or []:
            content = getattr(candidate, "content", None)
            if not content:
                continue
            for part in getattr(content, "parts", []) or []:
                part_text = getattr(part, "text", None)
                if isinstance(part_text, str):
                    text_chunks.append(part_text)

        return "".join(text_chunks).strip()

    def _build_thinking_config(self):
        if self.thinking_level is None and self.include_thoughts is None:
            return None

        thinking_kwargs = {}

        if self.thinking_level is not None:
            level_value = str(self.thinking_level).strip().upper()
            level_enum = getattr(self.types.ThinkingLevel, level_value, None)
            thinking_kwargs["thinking_level"] = level_enum or self.thinking_level

        if self.include_thoughts is not None:
            thinking_kwargs["include_thoughts"] = bool(self.include_thoughts)

        return self.types.ThinkingConfig(**thinking_kwargs)

    def query(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Optional[List[str]] = None
    ) -> str:
        config_kwargs = {
            "system_instruction": system_prompt,
            "temperature": self.temperature,
            "max_output_tokens": self.max_tokens,
            "response_mime_type": self.response_mime_type,
        }

        if self.response_json_schema:
            config_kwargs["response_json_schema"] = self.response_json_schema

        thinking_config = self._build_thinking_config()
        if thinking_config is not None:
            config_kwargs["thinking_config"] = thinking_config

        response = self.client.models.generate_content(
            model=self.model,
            contents=self._build_contents(
                user_prompt=user_prompt,
                images=images,
            ),
            config=self.types.GenerateContentConfig(**config_kwargs),
        )

        output_text = self._extract_text(response)
        if not output_text:
            raise RuntimeError(f"{self.model} returned empty content")

        return output_text
