import json
from pathlib import Path


class ScenarioProcessor:

    BASE_PATH_MAP = {
        "scenario": Path("examples/benchmarks/base_scenarios/scenario_collection")
    }

    @staticmethod
    def process(scenario_id: str) -> dict:


        try:
            prefix, code = scenario_id.split("_")
            episode = code[:3]
            scene = code[3:5]
            scenario = code[5:7]
        except Exception:
            raise ValueError(f"Invalid scenario_id format: {scenario_id}")


        if prefix not in ScenarioProcessor.BASE_PATH_MAP:
            raise ValueError(f"Unknown prefix: {prefix}")

        base_dir = ScenarioProcessor.BASE_PATH_MAP[prefix]
        target_dir = base_dir / episode / f"scene{scene}_scenario{scenario}"

        base_json_path = target_dir / "base.json"
        image_path = target_dir / "edit" / "group_labeled.png"

        if not base_json_path.exists():
            raise FileNotFoundError(f"base.json not found: {base_json_path}")

        if not image_path.exists():
            raise FileNotFoundError(f"group_labeled.png not found: {image_path}")


        with open(base_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)


        original_chars = data.get("character_original", [])
        new_chars = data.get("character", [])

        if len(original_chars) != len(new_chars):
            raise ValueError("character_original and character must have the same length")

        char_map = dict(zip(original_chars, new_chars))


        new_dialog = []
        for turn in data.get("dialog", []):
            old_char = turn.get("character")
            new_char = char_map.get(old_char, old_char)

            new_dialog.append({
                "character": new_char,
                "content": turn.get("content", "")
            })


        result = {
            "image": str(image_path),
            "character": data.get("character", []),
            "dialog_type": data.get("dialog_type"),
            "character_roles": data.get("character_roles", {}),
            "individual_informations": data.get("individual_informations", {}),
            "dialog": new_dialog
        }

        return result

