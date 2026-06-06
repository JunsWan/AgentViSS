import json
from pathlib import Path
from typing import Dict, Any, List, Tuple
from collections import defaultdict

import pandas as pd

from src.models.openai_client import LLM
from src.models.prompts import PromptGenerator
from src.config.api import API_CONFIG
from src.config.paths import BENCHMARKS_ROOT, BENCHMARK_DATASET_ROOT
from src.models.schemas import build_goal_emotion_schema


TASK_NAME = "goal_rebuild"
BASE_PREFIX = BENCHMARKS_ROOT

INPUT_FIELDS_KEEP = [
    "id",
    "source_scenario",
    "dialog_type",
    "character_roles",
    "conflict_risk",
    "base_json_path",   
    "profile_characteristics",
]


BASE_FIELDS_ADD = [
    "character",
    "individual_informations",
    "group_image",
    "individual_images",
    # Add more base fields here if needed.
]


DICT_COLS_FOR_PARQUET = [
    "character_roles",
    "individual_informations",
    "individual_images",
    "goals",
    "emotions",
    "emotion_descriptions",
]


def load_json_list(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    obj = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(obj, list):
        raise ValueError("Input must be a JSON list.")
    return obj


def resolve_base_json_path(base_json_path: str, base_prefix: Path = BASE_PREFIX) -> Path:
    """
    - If base_json_path is absolute, return it directly.
    - If it is relative, join it with base_prefix.
    """
    p = Path(base_json_path)
    if p.is_absolute():
        return p
    return (base_prefix / p).resolve()

def load_base_scene(base_json_path: str, cache: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    abs_path = resolve_base_json_path(base_json_path)
    cache_key = str(abs_path)

    if cache_key in cache:
        return cache[cache_key]

    if not abs_path.exists():
        raise FileNotFoundError(f"base_json_path not found: {abs_path} (from {base_json_path})")

    scene = json.loads(abs_path.read_text(encoding="utf-8"))
    cache[cache_key] = scene
    return scene


def validate_keys(output_obj: Dict[str, Any], profile_characteristics: Dict[str, Any]) -> None:
    in_keys = set(profile_characteristics.keys())
    out_keys = set(output_obj.keys())
    if out_keys != in_keys:
        missing = sorted(list(in_keys - out_keys))
        extra = sorted(list(out_keys - in_keys))
        raise ValueError(f"Key mismatch: missing={missing}, extra={extra}")



def parse_goal_emotion_output(output_obj: Dict[str, Any]) -> Tuple[Dict[str, List[str]], Dict[str, str], Dict[str, str]]:
    goals: Dict[str, List[str]] = {}
    emotions: Dict[str, str] = {}
    emo_desc: Dict[str, str] = {}

    for char, v in (output_obj or {}).items():
        if not isinstance(v, dict):
            v = {}

        raw_goal = v.get("goal", [])
        goal_list: List[str] = []

        # Compatibility: the model may occasionally still return a string.
        if isinstance(raw_goal, list):
            for x in raw_goal:
                s = str(x).strip()
                if s:
                    goal_list.append(s)
        elif isinstance(raw_goal, str):
            s = raw_goal.strip()
            if s:
                goal_list = [s]
        else:
            # Fallback to an empty list for all other types.
            goal_list = []

        if not goal_list:
            goal_list = [""]  # Fallback to keep downstream code from crashing.

        goals[char] = goal_list
        emotions[char] = str(v.get("initial_emotion", "")).strip()
        emo_desc[char] = str(v.get("description", "")).strip()

    return goals, emotions, emo_desc


import copy
from typing import Dict, Any

def merge_profile_into_individual_infos(
    individual_informations: Dict[str, Dict[str, Any]],
    profile_characteristics: Dict[str, Dict[str, Any]]
) -> Dict[str, Dict[str, Any]]:
    merged = copy.deepcopy(individual_informations) if isinstance(individual_informations, dict) else {}

    for char, prof in (profile_characteristics or {}).items():
        if char not in merged or not isinstance(merged.get(char), dict):
            merged[char] = {}

        merged[char]["personality"] = prof.get("personality", "")
        merged[char]["characteristics"] = prof.get("characteristics", "")
        merged[char]["expression style"] = prof.get("expression style", "")

    return merged



def compact_record(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Keep only the requested sampled fields, while retaining
    base_json_path/profile_characteristics for merging and traceability.
    """
    return {k: item.get(k) for k in INPUT_FIELDS_KEEP if k in item}


def save_bucket(out_dir: Path, records: List[Dict[str, Any]]):
    out_dir.mkdir(parents=True, exist_ok=True)

    # JSON
    (out_dir / "data.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def run_pipeline(
    input_sampled_json: str,
    output_root_dir: str = str(BENCHMARK_DATASET_ROOT),
    model: str = "gpt-4.1",
    max_tokens: int = 1200,
    temp: float = 0.2,
    seed: int = 0,
):
    samples = load_json_list(input_sampled_json)

    llm = LLM(API_CONFIG)
    pg = PromptGenerator()
    base_cache: Dict[str, Dict[str, Any]] = {}

    buckets = defaultdict(list)

    for i, item in enumerate(samples, 1):
        try:
            # -------- 1) Keep key sampled fields --------
            record = compact_record(item)

            base_json_path = record["base_json_path"]
            profile_characteristics = record.get("profile_characteristics", {}) or {}

            # -------- 2) Read base.json for prompt inputs and retained fields --------
            base_scene = load_base_scene(base_json_path, base_cache)
            background = base_scene.get("background", "")
            description = base_scene.get("description", "")

            # Base fields to retain
            record["character"] = base_scene.get("character", [])
            record["group_image"] = base_scene.get("group_image", "")
            record["group_image_labeled"] = base_scene.get("group_image_labeled", "")
            record["individual_images"] = base_scene.get("individual_images", {})
            record['background'] = background
            record['description'] = description
            # Merge the three personality fields into individual_informations.
            import copy

            base_infos = copy.deepcopy(base_scene.get("individual_informations", {}) or {})
            record["individual_informations"] = merge_profile_into_individual_infos(
                individual_informations=base_infos,
                profile_characteristics=profile_characteristics)


            # -------- 3) Build prompt --------
            data_for_prompt = {
                "dialog_type": record.get("dialog_type", ""),
                "background": background,
                "description": description,
                "character": record.get("character", []),
                "profile_characteristics": profile_characteristics,
            }
            prompt = pg.generate_prompt(TASK_NAME, data_for_prompt)

            characters = list(profile_characteristics.keys())
            response_format = build_goal_emotion_schema(characters)

            # -------- 4) Call the LLM for each character's goal, emotion, and description --------
            resp_text = llm.generate_response(
                model=model,
                system_prompt="you are a helpful assistant",
                user_text=prompt,
                images=None,
                max_tokens=max_tokens,
                temp=temp,
                seed=seed,
                response_format=response_format,
            )

            output_obj = json.loads(resp_text)
            validate_keys(output_obj, profile_characteristics)
            goals, emotions, emo_desc = parse_goal_emotion_output(output_obj)

            record["goals"] = goals
            record["emotions"] = emotions
            record["emotion_descriptions"] = emo_desc

            # -------- 5) Cleanup: profile_characteristics can be removed from final data if unused --------
            # Keep it if later analysis or alignment still depends on it.
            del record["profile_characteristics"]

            risk = record.get("conflict_risk", "")
            buckets[risk].append(record)

            if i % 10 == 0:
                print(f"[OK] processed {i}/{len(samples)}")

        except Exception as e:
            print(f"[WARN] failed at {i}/{len(samples)} id={item.get('id')} — {e}")

    # -------- 6) Persist by bucket: one data.json and one data.parquet per risk --------
    out_root = Path(output_root_dir)
    for risk in ["low", "medium", "high"]:
        out_dir = out_root / risk
        save_bucket(out_dir, buckets.get(risk, []))
        print(f"[SAVE] {risk} -> {out_dir}  count={len(buckets.get(risk, []))}")


if __name__ == "__main__":
    INPUT = str(BENCHMARK_DATASET_ROOT / "personality_test_2.json")
    run_pipeline(
        input_sampled_json=INPUT,
        output_root_dir=str(BENCHMARK_DATASET_ROOT / "generated_goal_splits"),
        model="gpt-4.1",
        max_tokens=3000,
        temp=0.2,
        seed=0,
    )
