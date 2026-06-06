import base64
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI


class OpenAIClient:
    def __init__(self, api_config: Dict[str, str]):
        self.client = OpenAI(api_key=api_config["key"], base_url=api_config["url"])

    @staticmethod
    def encode_image(file_path: Path) -> str:
        with open(file_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def generate_response(
        self,
        model: str,
        system_prompt: Optional[str],
        user_text: str,
        images: Optional[List[str]] = None,
        max_tokens: int = 1000,
        temp: float = 0.6,
        seed: Optional[int] = 0,
        response_format: Optional[Dict[str, Any]] = None,
        image_detail: str = "high",
    ) -> str:
        user_content: List[Dict[str, Any]] = [{"type": "text", "text": user_text}]
        for image_path in images or []:
            if not image_path:
                continue
            image_b64 = self.encode_image(Path(image_path))
            user_content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{image_b64}",
                    "detail": image_detail,
                },
            })

        kwargs: Dict[str, Any] = {}
        if response_format is not None:
            kwargs["response_format"] = response_format

        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt or "You are a helpful assistant."},
                {"role": "user", "content": user_content},
            ],
            max_tokens=max_tokens,
            temperature=temp,
            seed=seed,
            **kwargs,
        )

        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("LLM returned empty content")
        return content

    def edit_group_image(self, image: str, prompt: str, output_path: str, model: str = "gpt-image-1.5") -> None:
        with open(image, "rb") as image_file:
            response = self.client.images.edit(
                model=model,
                image=image_file,
                prompt=prompt,
                quality="high",
                n=1,
            )
        self._write_image_response(response, output_path)

    def edit_individual_image(self, image: str, prompt: str, output_path: str, model: str = "gpt-image-1") -> None:
        with open(image, "rb") as image_file:
            response = self.client.images.edit(
                model=model,
                image=[image_file],
                prompt=prompt,
                quality="high",
                n=1,
            )
        self._write_image_response(response, output_path)

    @staticmethod
    def _write_image_response(response, output_path: str) -> None:
        image_base64 = response.data[0].b64_json
        image_bytes = base64.b64decode(image_base64)
        with open(output_path, "wb") as f:
            f.write(image_bytes)


class LLM(OpenAIClient):
    pass


class GptImage(OpenAIClient):
    def group_edit(self, image, prompt, output_path):
        return self.edit_group_image(image=image, prompt=prompt, output_path=output_path)

    def individual_edit(self, image, prompt, output_path):
        return self.edit_individual_image(image=image, prompt=prompt, output_path=output_path)
