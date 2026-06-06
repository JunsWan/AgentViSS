from pathlib import Path
import json
import os
from openai import OpenAI
import base64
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


class GPT54Deployer:

    def __init__(self, config_file: str | Path):
        cfg = load_model_config(config_file, "gpt-5.4")

        self.model = cfg["model"]
        self.temperature = cfg["temperature"]
        self.max_tokens = cfg["max_tokens"]

        self.client = OpenAI(
            api_key=cfg.get("api_key") or os.getenv("GPT_API_KEY", ""),
            base_url=cfg.get("base_url") or os.getenv("GPT_BASE_URL", ""),
        )

    @staticmethod
    def _encode_image(path: Path) -> str:
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        suffix = path.suffix.lower()
        mime = "image/png" if suffix == ".png" else "image/jpeg"
        return f"data:{mime};base64,{b64}"

    def query(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Optional[List[str]] = None
    ) -> str:
        input_blocks = []


        input_blocks.append({
            "role": "system",
            "content": system_prompt
        })


        user_content = [{"type": "input_text", "text": user_prompt}]

        if images:
            for img in images:
                try:
                    data_url = self._encode_image(Path(img))
                    user_content.append({
                    "type": "input_image",
                    "image_url": data_url
                })
                except Exception as e:
                    print(f"[WARN] Image load failed: {img} — {e}")

        input_blocks.append({
            "role": "user",
            "content": user_content
        })

        response = self.client.responses.create(
            model=self.model,
            input=input_blocks,
            max_output_tokens=self.max_tokens,
            text={
                "format": {
                "type": "json_object"
                    }
                },
            reasoning={"effort": "medium"}
            )


        output_text = response.output_text
        if not output_text:
            raise RuntimeError("GPT-5.4 returned empty output")

        return output_text
