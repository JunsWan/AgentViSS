from pathlib import Path
import torch
from PIL import Image
import os
from diffusers import LongCatImageEditPipeline


class LongcatImageEditor:
    """
    Adapter for LongChat / LongCat Image Edit pipeline.
    Conforms to SocialSimulationEngine expectations.

    Usage:
        editor = LongchatImageEditor(
            model_path="xxx",
            out_dir=Path("data/images/edited_individual"),
            steps=30
        )
        new_path = editor.edit(image_path, prompt, character)
    """

    def __init__(
        self,
        model_path: str,
        steps: int = 30,
        edit_device: str = "0",
        guidance_scale: float = 4.5,
        enable_cpu_offload: bool = True,
    ):
        self.steps = steps
        self.guidance_scale = guidance_scale

        device = torch.device(f"cuda:{edit_device}")

        self.pipeline = LongCatImageEditPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
        )

        if enable_cpu_offload:
            self.pipeline.enable_model_cpu_offload(gpu_id=int(edit_device))
        else:
            self.pipeline.to(device)


        print("[LongcatImageEditor] Model loaded successfully.")

    def edit(
        self,
        image_path: Path,
        edit_prompt: str,
        character: str,
        round_idx: int,
        EDITED_INDIVIDUAL_DIR: str,
        negative_prompt: str = "",
        seed: int | None = None,
    ) -> Path:

        image = Image.open(image_path).convert("RGB")
        image = self._preprocess_image(image, max_side=512)


        generator = None
        if seed is not None:
            generator = torch.Generator(device=f"cuda:{0}").manual_seed(seed)

        result = self.pipeline(
            image=image,
            prompt=edit_prompt,
            negative_prompt=negative_prompt,
            guidance_scale=self.guidance_scale,
            num_inference_steps=self.steps,
            num_images_per_prompt=1,
            generator=generator,
        ).images[0]

        out_path = self._make_output_path(EDITED_INDIVIDUAL_DIR,character,round_idx)
        result.save(out_path)

        return out_path

    # --------------------------------------------------
    # Helpers
    # --------------------------------------------------
    def _make_output_path(self, EDITED_INDIVIDUAL_DIR:str, character: str, round_idx: int) -> Path:
        fname = f"{character}_edited_{round_idx}.jpg"
        return EDITED_INDIVIDUAL_DIR / fname

    def _preprocess_image(
        self,
        image: Image.Image,
        max_side: int = 512,
    ) -> Image.Image:
        """
        Resize image so that max(H, W) <= max_side, keeping aspect ratio.
        """

        w, h = image.size
        max_hw = max(w, h)

        if max_hw <= max_side:
            return image  # No resizing needed.

        scale = max_side / max_hw
        new_w = int(w * scale)
        new_h = int(h * scale)

        return image.resize((new_w, new_h), Image.LANCZOS)
