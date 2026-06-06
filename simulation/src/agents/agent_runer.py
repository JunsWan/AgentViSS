from __future__ import annotations
import json
from typing import Any
from src.core.types import AgentOutput
from src.agents.schemas import MULTI_AGENT_OUTPUT_SCHEMA


def run_agent(
    llm,
    system_prompt: str,
    user_prompt: str,
    images: list[str],
    mode: str,
    image_detail: str | None = None,
) -> AgentOutput:
    del mode
    schema = MULTI_AGENT_OUTPUT_SCHEMA

    last_raw: str | None = None
    last_err: Exception | None = None

    for attempt in range(1, 6):
        try:
            raw = llm(
                system_prompt=system_prompt,
                text=user_prompt,
                images=images,
                response_schema=schema,
                max_tokens=30000,
                temp=0.8,
                resized_height=448,
                resized_width=448,
            )
            last_raw = raw

            data: Any = json.loads(raw)

            return AgentOutput(**data)

        except Exception as e:
            last_err = e
            continue

    raise ValueError(
        "Agent failed after 3 attempts.\n"
        f"Last error: {type(last_err).__name__}: {last_err}\n"
        f"Last raw: {last_raw}"
    ) from last_err
