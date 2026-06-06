from pathlib import Path
from openai import OpenAI
import base64
import json
import os
from typing import List, Optional
import time
import random
from mimetypes import guess_type

class LLMConfig:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "gpt-5.4",
        temperature: float = 0.7,
        seed: int = 42,
        max_tokens: int = 150
    ):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens

    @staticmethod
    def load(file: str | Path) -> "LLMConfig":


        file_path = Path(file)
        config_data = json.loads(file_path.read_text(encoding="utf8"))
        return LLMConfig(**config_data)



class LLM:
    def __init__(self, config_file: str | Path = Path("config.json")) -> None:
        self._config = LLMConfig.load(config_file)
        self._client = OpenAI(
            api_key=self._config.api_key or os.getenv("SCENARIO_LLM_API_KEY", ""),
            base_url=self._config.base_url or os.getenv("SCENARIO_LLM_BASE_URL", ""),
        )

    @staticmethod
    def encode_image(file_path: Path) -> str:
        with open(file_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def __call__(
        self,
        system_prompt: str,
        text: str,
        images: Optional[List[str]] = None,
        max_tokens: Optional[int] = None,
        temp: Optional[float] = None,
        seed: Optional[int] = None,
        model: Optional[str] = None,
    ) -> str:
        return self._query_llm(
            system_prompt,
            text,
            images,
            model or self._config.model,
            max_tokens or self._config.max_tokens,
            temp if temp is not None else self._config.temperature,
            seed if seed is not None else self._config.seed,
        )

    def _query_llm(
    self,
    system_prompt: str,
    user_text: str,
    images: Optional[List[str]],
    model: str,
    max_tokens: int,
    temp: float,
    seed: Optional[int],
) -> str:
        system_msg = {
        "role": "system",
        "content": system_prompt
    }
        user_content = [{"type": "text", "text": user_text}]
        if images:
            valid_images = [img for img in images if img and isinstance(img, str)]
            loaded_image_count = 0

            for img_path in valid_images:
                try:
                    img_path_obj = Path(img_path)
                    img_b64 = self.encode_image(img_path_obj)

                    mime_type, _ = guess_type(img_path_obj)
                    if mime_type is None:
                        mime_type = "image/jpeg"

                    user_content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{img_b64}"
                        },
                        "detail": "high"
                    })

                    loaded_image_count += 1
                    print(
                    f"[IMAGE] Loaded ({loaded_image_count}): {img_path} | "
                    f"MIME: {mime_type} | Size: {len(img_b64)} chars"
                    )

                except Exception as e:
                    raise RuntimeError(f"[IMAGE ERROR] Failed to load image: {img_path}") from e

            if images and loaded_image_count == 0:
                raise RuntimeError(
                    "[IMAGE ERROR] Images were provided but none could be loaded."
                )
        user_msg = {"role": "user", "content": user_content}

        max_retries = 5
        base_delay = 1
        max_delay = 30

        for attempt in range(max_retries):
            try:
                response = self._client.chat.completions.create(
                model=model,
                messages=[system_msg, user_msg],
                max_tokens=max_tokens,
                temperature=temp,
                seed=seed,
                response_format={"type": "json_object"},
            )

                content = response.choices[0].message.content

                if content is None:
                    raise RuntimeError("LLM returned empty content")

                return content

            except Exception as e:

                if attempt == max_retries - 1:
                    raise RuntimeError(f"LLM request failed after {max_retries} attempts: {e}")


                sleep_time = min(base_delay * (2 ** attempt), max_delay)


                sleep_time += random.uniform(0, 0.5)

                print(
                f"[RETRY] Attempt {attempt + 1} failed: {e}. "
                f"Retrying in {sleep_time:.2f} seconds..."
            )

                time.sleep(sleep_time)
