from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List
import time
import json

from src.utils.file_utils import ensure_dir

@dataclass
class MemoryLogger:
    """
    Record each round:
    - prompts
    - images
    - agent output
    - key state fields when needed
    """
    log_dir: Path


    def save_final_json(self, records: List[Dict[str, Any]], path: Path) -> None:
        ensure_dir(path.parent)
        path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    def save_final_csv(self, rows: List[List[str]], path: Path) -> None:
        import csv
        ensure_dir(path.parent)
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["turn","speaker","system_prompt","user_prompt","images","agent_output_json"])
            writer.writerows(rows)
