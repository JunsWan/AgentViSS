import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from src.config.paths import (
    BENCHMARKS_ROOT,
    FINAL_BENCH_JSON,
    resolve_benchmarks_path,
)


REQUIRED_FIELDS = {
    "id",
    "source_scenario",
    "dialog_type",
    "character_roles",
    "conflict_risk",
    "base_json_path",
    "character",
    "group_image",
    "group_image_labeled",
    "individual_images",
    "individual_informations",
    "background",
    "description",
    "goals",
    "emotions",
    "emotion_descriptions",
}

GOAL_TASK_FIELDS = {
    "expression_task",
    "characteristic_task",
    "interaction_regulation_task",
    "interaction_outcome_task",
}


def _load_records(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Final bench must be a JSON list: {path}")
    return data


def _check_path(errors: List[str], record_id: str, field: str, path_value: Any) -> None:
    if not isinstance(path_value, str) or not path_value:
        errors.append(f"{record_id}: {field} is empty or not a string")
        return

    resolved = resolve_benchmarks_path(path_value)
    if not resolved.exists():
        errors.append(f"{record_id}: {field} does not exist under {BENCHMARKS_ROOT}: {path_value}")


def validate_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    errors: List[str] = []
    risk_counts = Counter()
    dialog_counts = Counter()

    seen_ids = set()
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            errors.append(f"record[{idx}] is not an object")
            continue

        record_id = str(rec.get("id") or f"record[{idx}]")
        if record_id in seen_ids:
            errors.append(f"{record_id}: duplicate id")
        seen_ids.add(record_id)

        missing_fields = sorted(REQUIRED_FIELDS - set(rec))
        if missing_fields:
            errors.append(f"{record_id}: missing fields {missing_fields}")

        risk_counts[rec.get("conflict_risk")] += 1
        dialog_counts[rec.get("dialog_type")] += 1

        _check_path(errors, record_id, "base_json_path", rec.get("base_json_path"))
        _check_path(errors, record_id, "group_image", rec.get("group_image"))
        _check_path(errors, record_id, "group_image_labeled", rec.get("group_image_labeled"))

        characters = rec.get("character")
        if not isinstance(characters, list) or not characters:
            errors.append(f"{record_id}: character must be a non-empty list")
            characters = []

        individual_images = rec.get("individual_images")
        if not isinstance(individual_images, dict):
            errors.append(f"{record_id}: individual_images must be an object")
            individual_images = {}

        for character in characters:
            if character not in individual_images:
                errors.append(f"{record_id}: missing individual image for {character}")
                continue
            _check_path(errors, record_id, f"individual_images.{character}", individual_images[character])

        goals = rec.get("goals")
        if not isinstance(goals, dict):
            errors.append(f"{record_id}: goals must be an object")
            continue

        for character in characters:
            character_goals = goals.get(character)
            if not isinstance(character_goals, dict):
                errors.append(f"{record_id}: goals.{character} must be an object")
                continue
            missing_goal_fields = sorted(GOAL_TASK_FIELDS - set(character_goals))
            if missing_goal_fields:
                errors.append(f"{record_id}: goals.{character} missing {missing_goal_fields}")

    return {
        "records": len(records),
        "errors": errors,
        "risk_counts": dict(risk_counts),
        "dialog_counts": dict(dialog_counts),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate final benchmark data.json paths and schema.")
    parser.add_argument("--input", default=str(FINAL_BENCH_JSON), help="Path to final benchmark data.json")
    parser.add_argument("--json", action="store_true", help="Print machine-readable validation summary")
    args = parser.parse_args()

    input_path = Path(args.input)
    records = _load_records(input_path)
    summary = validate_records(records)

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"input: {input_path}")
        print(f"records: {summary['records']}")
        print(f"risk_counts: {summary['risk_counts']}")
        print(f"dialog_counts: {summary['dialog_counts']}")
        print(f"errors: {len(summary['errors'])}")
        for error in summary["errors"][:50]:
            print(f"- {error}")
        if len(summary["errors"]) > 50:
            print(f"... {len(summary['errors']) - 50} more")

    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
