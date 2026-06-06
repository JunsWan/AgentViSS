from __future__ import annotations

import json
from typing import Any, Dict

from src.core.types import VisionDescriptionResult
from src.agents.schemas import GROUP_IMAGE_DESCRIPTION_SCHEMA, COLLAGE_DESCRIPTION_SCHEMA


def _run_with_schema(
    llm,
    system_prompt: str,
    user_prompt: str,
    image_path: str,
    response_schema: Dict[str, Any],
) -> VisionDescriptionResult:
    last_raw: str | None = None
    last_err: Exception | None = None

    for _attempt in range(1, 4):
        try:
            raw = llm(
                system_prompt=system_prompt,
                text=user_prompt,
                images=[image_path],
                response_schema=response_schema,
                max_tokens=12000,
                temp=0.8,
                resized_height=448,
                resized_width=448,
            )
            last_raw = raw
            parsed = json.loads(raw)
            return VisionDescriptionResult(
                parsed=parsed,
                raw=raw,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                image_paths=[image_path],
            )
        except Exception as e:
            last_err = e
            continue

    raise ValueError(
        "Vision description failed after 3 attempts.\n"
        f"Last error: {type(last_err).__name__}: {last_err}\n"
        f"Last raw: {last_raw}"
    ) from last_err


def describe_group_image(
    llm,
    system_prompt: str,
    user_prompt: str,
    image_path: str,
) -> VisionDescriptionResult:
    return _run_with_schema(
        llm=llm,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        image_path=image_path,
        response_schema=GROUP_IMAGE_DESCRIPTION_SCHEMA,
    )


def describe_collage_for_speaker(
    llm,
    system_prompt: str,
    user_prompt: str,
    image_path: str,
) -> VisionDescriptionResult:
    return _run_with_schema(
        llm=llm,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        image_path=image_path,
        response_schema=COLLAGE_DESCRIPTION_SCHEMA,
    )
