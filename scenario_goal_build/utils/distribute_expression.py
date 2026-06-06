import json
import random
from pathlib import Path

INPUT_ROOT = Path("outputs/scenario_goal_build/scenario_correspond")
OUTPUT_ROOT = Path("outputs/scenario_goal_build/scenario_expression")
RECORD_PATH = OUTPUT_ROOT / "group_assignment.json"

ALL_STYLES = [
    "Honest Signaling",
    "Strategic Withholding",
    "Deception",
    "Exaggeration",
    "Suppression"
]

NON_HONEST = ALL_STYLES[1:]
assignment_record = {}


def assign_styles(chars, mode):
    result = {}

    if mode == "G1":
        for c in chars:
            result[c] = "Honest Signaling"

    elif mode == "G3":
        for c in chars:
            result[c] = random.choice(NON_HONEST)

    else:
        tmp = list(chars)
        random.shuffle(tmp)

        if len(tmp) >= 2:
            result[tmp[0]] = "Honest Signaling"
            result[tmp[1]] = random.choice(NON_HONEST)
            for c in tmp[2:]:
                result[c] = random.choice(ALL_STYLES)
        else:
            result[tmp[0]] = "Honest Signaling"

    return result


def process_level(level):
    input_path = INPUT_ROOT / level / "data.json"
    output_dir = OUTPUT_ROOT / level
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"[{level}] total items: {len(data)}")


    ids = [item["id"] for item in data]


    if len(ids) != len(set(ids)):
        raise ValueError(f"[ERROR] {level} contains duplicate ids!")

    random.shuffle(ids)

    n = len(ids)

    g1 = ids[: n // 5]
    g2 = ids[n // 5: n * 3 // 5]
    g3 = ids[n * 3 // 5:]

    print(f"[{level}] G1={len(g1)}, G2={len(g2)}, G3={len(g3)}")

    assignment_record[level] = {
        "G1": g1,
        "G2": g2,
        "G3": g3
    }

    id_to_mode = {i: "G1" for i in g1}
    id_to_mode.update({i: "G2" for i in g2})
    id_to_mode.update({i: "G3" for i in g3})

    for item in data:
        mode = id_to_mode[item["id"]]
        styles = assign_styles(item["character"], mode)

        for c in item["character"]:
            item["individual_informations"][c]["expression style"] = styles[c]

    with open(output_dir / "data.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


for level in ["high", "medium", "low"]:
    process_level(level)

with open(RECORD_PATH, "w", encoding="utf-8") as f:
    json.dump(assignment_record, f, indent=2, ensure_ascii=False)

print("[DONE]")
