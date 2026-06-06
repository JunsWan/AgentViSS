from __future__ import annotations

import os
from argparse import Namespace
from pathlib import Path

from run_simulation import run_batch


def build_args() -> Namespace:
    base_dir = Path(__file__).resolve().parent

    return Namespace(
        # Required
        scenario_json=os.getenv(
            "SIM_SCENARIO_JSON",
            str(base_dir / "example_inputs" / "scenario_list.json"),
        ),
        key=-1,  # 0/1 for API config, -1 for local model

        # Optional
        completed_log=os.getenv(
            "SIM_COMPLETED_LOG",
            str(base_dir / "records" / "completed_ids.jsonl"),
        ),
        local_model=os.getenv("SIM_LOCAL_MODEL", "Qwen3.5-9B"),  # required only when key=-1
        editor_url=os.getenv("SIM_EDITOR_URL", ""),
        mode="text_only",   #VALID_MODES = {"text_only", "text_with_emotion", "multimode"}
    )


if __name__ == "__main__":
    run_batch(build_args())
