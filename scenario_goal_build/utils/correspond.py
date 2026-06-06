import json
from pathlib import Path
from collections import defaultdict


SRC_DIR = Path("outputs/scenario_goal_build/build_background")
TARGET_ROOT = Path("examples/benchmark_dataset")
OUT_ROOT = Path("outputs/scenario_goal_build/scenario_correspond")

OUT_ROOT.mkdir(parents=True, exist_ok=True)


mapping = {}

for file in SRC_DIR.glob("*.json"):
    with open(file, "r", encoding="utf-8") as f:
        data = json.load(f)

    scenario_id = data.get("scenario_id")

    if not scenario_id:
        continue

    mapping[scenario_id] = {
        "background": data.get("background", ""),
        "description": data.get("description", "")
    }

print(f"[INFO] Loaded {len(mapping)} scenarios from source.")


levels = ["high", "medium", "low"]

for level in levels:
    input_path = TARGET_ROOT / level / "data.json"
    output_dir = OUT_ROOT / level
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "data.json"

    with open(input_path, "r", encoding="utf-8") as f:
        data_list = json.load(f)

    match_count = 0
    missing = []

    for item in data_list:
        source_id = item.get("source_scenario")

        if source_id in mapping:
            item["background"] = mapping[source_id]["background"]
            item["description"] = mapping[source_id]["description"]
            match_count += 1
        else:
            missing.append(source_id)


    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data_list, f, indent=2, ensure_ascii=False)

    print(f"[{level.upper()}] matched: {match_count}, missing: {len(missing)}")

    if missing:
        print(f"[WARNING] Missing examples (first 5): {missing[:5]}")

print("[DONE] All files processed.")
