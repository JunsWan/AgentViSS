from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from PIL import Image, ImageDraw

from src.utils.file_utils import ensure_dir

@dataclass
class ImageComposer:
    out_dir: Path
    tile_size: Tuple[int, int] = (384, 384)
    padding: int = 8
    gap: int = 16                 # Gap between vertically stacked images.
    header_h: int = 40            # Default header height; total height is th + header_h.

    def __post_init__(self):
        ensure_dir(self.out_dir)

    def _open_fit(self, path: str) -> Image.Image:
        im = Image.open(path).convert("RGB")
        return im.resize(self.tile_size)

    def _build_others_collage_image(
        self,
        ordered_characters: List[str],
        images_map: Dict[str, str],
        title: str,
    ) -> Image.Image:
        # Preserve the current behavior: include every ordered character.
        characters = [c for c in ordered_characters]  # if c != exclude_name

        tw, th = self.tile_size
        if not characters:
            canvas = Image.new("RGB", (tw, th), (240, 240, 240))
            return canvas

        W = len(characters) * tw + (len(characters) + 1) * self.padding
        H = th + self.header_h
        canvas = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        draw.text((self.padding, 10), title, fill=(0, 0, 0))

        x = self.padding
        y = self.header_h - 10
        for name in characters:
            tile = self._open_fit(images_map[name])
            canvas.paste(tile, (x, y))
            draw.rectangle([x, y, x + tw, y + 22], fill=(255, 255, 255))
            draw.text((x + 6, y + 4), name, fill=(0, 0, 0))
            x += tw + self.padding

        return canvas

    def make_others_collage(
        self,
        ordered_characters: List[str],
        images_map: Dict[str, str],
        title: str,
        out_name_prefix: str,
        *,
        save: bool = True,
        return_image: bool = False,
    ):
        """
        - save=True: save to out_dir/out_name_prefix.png
        - return_image=True: return PIL.Image, often with save=False for in-memory use
        """
        img = self._build_others_collage_image(
            ordered_characters=ordered_characters,
            images_map=images_map,
            title=title,
        )

        out_path = self.out_dir / f"{out_name_prefix}.png"
        if save:
            img.save(out_path)

        if return_image:
            return img
        return str(out_path)

    def make_prev_curr_stacked(
        self,
        ordered_characters: List[str],
        exclude_name: str,
        prev_images_map: Dict[str, str],
        curr_images_map: Dict[str, str],
        out_name_prefix: str,
        prev_title: str = "Previous",
        curr_title: str = "Current",
        *,
        bg_color=(255, 255, 255),
        align_width: bool = True,
    ) -> str:
        """
        Save only the stacked prev-on-top/current-on-bottom collage.
        """
        # 1) Build two collages without saving them.
        prev_img: Image.Image = self.make_others_collage(
            ordered_characters=ordered_characters,
            images_map=prev_images_map,
            title=prev_title,
            out_name_prefix=out_name_prefix + "_prev_tmp",
            save=False,
            return_image=True,
        )
        curr_img: Image.Image = self.make_others_collage(
            ordered_characters=ordered_characters,
            images_map=curr_images_map,
            title=curr_title,
            out_name_prefix=out_name_prefix + "_curr_tmp",
            save=False,
            return_image=True,
        )

        # 2) Optionally align widths using the smaller width to avoid upscaling blur.
        if align_width:
            target_w = min(prev_img.width, curr_img.width)
            if prev_img.width != target_w:
                new_h = int(prev_img.height * target_w / prev_img.width)
                prev_img = prev_img.resize((target_w, new_h), Image.BICUBIC)
            if curr_img.width != target_w:
                new_h = int(curr_img.height * target_w / curr_img.width)
                curr_img = curr_img.resize((target_w, new_h), Image.BICUBIC)

        out_w = max(prev_img.width, curr_img.width)
        out_h = prev_img.height + self.gap + curr_img.height
        canvas = Image.new("RGB", (out_w, out_h), bg_color)

        x1 = (out_w - prev_img.width) // 2
        x2 = (out_w - curr_img.width) // 2
        canvas.paste(prev_img, (x1, 0))
        canvas.paste(curr_img, (x2, prev_img.height + self.gap))

        out_path = self.out_dir / f"{out_name_prefix}.png"
        canvas.save(out_path)
        return str(out_path)
