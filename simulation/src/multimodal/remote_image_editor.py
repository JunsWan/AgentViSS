from __future__ import annotations

from pathlib import Path
import requests


class RemoteImageEditor:
    def __init__(self, endpoint: str = "", timeout: int = 1800):
        self.endpoint = endpoint
        self.timeout = timeout

    def edit(
        self,
        image_path: Path,
        edit_prompt: str,
        character: str,
        round_idx: int,
        EDITED_INDIVIDUAL_DIR: Path,
        negative_prompt: str = "",
        seed: int | None = None,
    ) -> Path:
        payload = {
            "image_path": str(image_path),
            "edit_prompt": edit_prompt,
            "character": character,
            "round_idx": int(round_idx),
            "edited_dir": str(EDITED_INDIVIDUAL_DIR),
            "negative_prompt": negative_prompt,
            "seed": seed,
        }

        r = requests.post(self.endpoint, json=payload, timeout=self.timeout)
        r.raise_for_status()
        out_path = r.json()["out_path"]
        return Path(out_path)
