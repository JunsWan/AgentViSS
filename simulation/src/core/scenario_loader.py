from __future__ import annotations
from pathlib import Path
from typing import Any, Dict
from src.core.types import SimulationInput
from src.utils.json_utils import read_json
from src.configs.configs import BENCHMARKS_ROOT

def resolve(root: Path, p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (root / p)

def load_simulation_input(scenario: Dict) -> SimulationInput:
    data: Dict[str, Any] = scenario

    # Backward compatibility: individual_images may be a list, so zip it with characters.
    indiv = data["individual_images"]
    if isinstance(indiv, list):
        indiv = dict(zip(data["character"], indiv))

    return SimulationInput(
        id=str(data["id"]),
        character=list(data["character"]),
        goals=dict(data["goals"]),
        individual_informations=dict(data["individual_informations"]),
        background=str(data["background"]),
        description=str(data["description"]),
        group_image=str(resolve(BENCHMARKS_ROOT, data["group_image_labeled"])),
        individual_images={k: str(resolve(BENCHMARKS_ROOT, v)) for k, v in indiv.items()},
        emotions=data['emotions'],
        emotion_descriptions=data['emotion_descriptions'],
        meta=data
    )
