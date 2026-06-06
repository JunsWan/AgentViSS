from pathlib import Path
import os
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from src.configs.configs import IMAGE_EDIT_MODEL
from src.multimodal.image_editor import LongcatImageEditor


app = FastAPI(title="Remote Longcat Image Editor")

editor = LongcatImageEditor(
    model_path=IMAGE_EDIT_MODEL,
    steps=25,
    edit_device="0",
    enable_cpu_offload=True,
)

print("[editor_server] Editor loaded. Ready to accept requests.")


class EditRequest(BaseModel):
    image_path: str
    edit_prompt: str
    character: str
    round_idx: int
    edited_dir: str  # EDITED_INDIVIDUAL_DIR
    negative_prompt: str = ""
    seed: int | None = None


class EditResponse(BaseModel):
    out_path: str


@app.post("/edit", response_model=EditResponse)
def edit(req: EditRequest):
    img_path = Path(req.image_path)
    edited_dir = Path(req.edited_dir)

    if not img_path.exists():
        raise FileNotFoundError(f"image_path not found: {img_path}")

    edited_dir.mkdir(parents=True, exist_ok=True)

    out_path = editor.edit(
        image_path=img_path,
        edit_prompt=req.edit_prompt,
        character=req.character,
        round_idx=req.round_idx,
        EDITED_INDIVIDUAL_DIR=edited_dir,
        negative_prompt=req.negative_prompt,
        seed=req.seed,
    )

    return {"out_path": str(out_path)}


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.environ["EDITOR_HOST"],
        port=int(os.environ.get("EDITOR_PORT", "1020")),
    )
