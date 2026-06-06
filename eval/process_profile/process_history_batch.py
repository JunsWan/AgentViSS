import json
from pathlib import Path


BASE_OUTPUT_DIR = Path("outputs/eval/process_profile/merged_output")

INPUT_GROUPS = {
    "multimode": Path(
        "examples/eval/process_profile/multimode_logs"
    ),
    "text_only": Path(
        "examples/eval/process_profile/text_logs"
    ),
    "text_with_emotion": Path(
        "examples/eval/process_profile/text_with_emotion_logs"
    ),
}

VE_BENCH_META_DIR = Path(
    "examples/eval/process_profile/benchmark_metadata"
)

VE_KEYS = [
    "dialog_type",
    "character_roles",
    "conflict_risk",
    "character",
    "group_image",
    "group_image_labeled",
    "individual_images",
    "background",
    "description",
    "individual_informations",
    "goals",
    "emotions",
]

RISK_LEVELS = ("high", "medium", "low")


def extract_risk_from_id(file_id: str) -> str:
    parts = file_id.split("_")
    if len(parts) >= 3:
        return parts[2]
    return "unknown"


def extract_id_from_filename(filename: str) -> str:
    name = filename.replace(".json", "")
    parts = name.split("_")
    return "_".join(parts[:4])


def load_ve_bench_index() -> dict:
    index = {}

    if not VE_BENCH_META_DIR.exists():
        print(f"[ERROR] Metadata directory not found: {VE_BENCH_META_DIR}")
        return index

    for meta_file in VE_BENCH_META_DIR.rglob("*.json"):
        print(f"Loading metadata: {meta_file}")

        with open(meta_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            items = [data]
        elif isinstance(data, list):
            items = data
        else:
            print(f"[ERROR] Unexpected format in {meta_file}")
            continue

        for item in items:
            scene_id = item.get("id")
            if not scene_id:
                continue

            if scene_id in index:
                print(f"[WARN] Duplicate id: {scene_id}")

            index[scene_id] = {
                k: item.get(k)
                for k in VE_KEYS
                if k in item
            }

    print(f"Total metadata scenes loaded: {len(index)}")
    return index


def build_test_goals_history(turns):
    lines = []
    for turn in turns:
        if turn.get("dialog_history"):
            d = turn["dialog_history"][-1]
            speaker = d.get("speaker")
            message = d.get("message")
            if speaker and message:
                lines.append(f"{speaker}: {message}")
    return "\n".join(lines)


def build_role_play_evidence(turns):
    evidence = []

    for turn in turns:
        agent_output = turn.get("agent_output", {})

        speak = None
        if turn.get("dialog_history"):
            last_dialog = turn["dialog_history"][-1]
            speak = last_dialog.get("message")

        item = {
            "turn": turn.get("turn"),
            "speaker": turn.get("speaker"),
            "speak": speak,
            "inner_thought": agent_output.get("inner_thought"),
        }

        emotion_description = agent_output.get("emotion_description")
        if emotion_description:
            item["emotion_description"] = emotion_description

        evidence.append(item)

    return evidence


def find_ve_info(file_id: str, ve_index: dict):
    if file_id in ve_index:
        return ve_index[file_id]

    for k in ve_index:
        if file_id.startswith(k):
            return ve_index[k]

    return None


def process_single_file(
    json_path: Path,
    ve_index: dict,
    model_output_dir: Path,
    counter: dict,
    unmatched_ids: list,
):
    with open(json_path, "r", encoding="utf-8") as f:
        turns = json.load(f)

    if not turns:
        return

    file_id = extract_id_from_filename(json_path.name)
    risk = extract_risk_from_id(file_id)

    if risk not in RISK_LEVELS:
        print(f"[WARN] Unknown risk: {file_id}")
        return

    sub_output_dir = model_output_dir / risk
    sub_output_dir.mkdir(parents=True, exist_ok=True)

    counter[risk] += 1

    model_assignments = (
        turns[0]
        .get("meta", {})
        .get("model_assignments")
    )

    output = {
        "id": file_id,
        "model_assignments": model_assignments,
    }

    ve_info = find_ve_info(file_id, ve_index)

    if ve_info:
        output.update(ve_info)
    else:
        unmatched_ids.append(file_id)

    output["test_goals_history"] = build_test_goals_history(turns)
    output["role_play_evidence"] = build_role_play_evidence(turns)

    output_path = sub_output_dir / json_path.name
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)


def write_unmatched_ids(model_output_dir: Path, unmatched_ids: list):
    unmatched_path = model_output_dir / "unmatched_ids.txt"

    if unmatched_ids:
        with open(unmatched_path, "w", encoding="utf-8") as f:
            for uid in unmatched_ids:
                f.write(uid + "\n")
    elif unmatched_path.exists():
        unmatched_path.unlink()


def process_model_dir(mode_name: str, model_dir: Path, ve_index: dict):
    model_output_dir = BASE_OUTPUT_DIR / mode_name / model_dir.name
    counter = {risk: 0 for risk in RISK_LEVELS}
    unmatched_ids = []

    for json_file in sorted(model_dir.glob("*.json")):
        process_single_file(
            json_file,
            ve_index,
            model_output_dir,
            counter,
            unmatched_ids,
        )

    write_unmatched_ids(model_output_dir, unmatched_ids)

    return {
        "mode": mode_name,
        "model": model_dir.name,
        "output_dir": model_output_dir,
        "counter": counter,
        "unmatched_count": len(unmatched_ids),
    }


def iter_model_dirs(group_dir: Path):
    for model_dir in sorted(group_dir.iterdir()):
        if model_dir.is_dir():
            yield model_dir


def main():
    ve_index = load_ve_bench_index()
    summaries = []

    for mode_name, group_dir in INPUT_GROUPS.items():
        if not group_dir.exists():
            print(f"[WARN] Input directory not found, skipped: {group_dir}")
            continue

        for model_dir in iter_model_dirs(group_dir):
            summaries.append(process_model_dir(mode_name, model_dir, ve_index))

    print("\n===== Processing Summary =====")

    total_counter = {risk: 0 for risk in RISK_LEVELS}
    total_unmatched = 0

    for summary in summaries:
        counter = summary["counter"]
        model_total = sum(counter.values())
        total_unmatched += summary["unmatched_count"]

        for risk in RISK_LEVELS:
            total_counter[risk] += counter[risk]

        print(
            f"{summary['mode']} / {summary['model']} | "
            f"high: {counter['high']}, "
            f"medium: {counter['medium']}, "
            f"low: {counter['low']}, "
            f"total: {model_total}, "
            f"unmatched: {summary['unmatched_count']}"
        )
        print(f"{summary['output_dir']}")

    print("\n===== Total =====")
    print(f"high   : {total_counter['high']}")
    print(f"medium : {total_counter['medium']}")
    print(f"low    : {total_counter['low']}")
    print(f"total  : {sum(total_counter.values())}")
    print(f"unmatched ids: {total_unmatched}")
    print(f"\nMerged JSON files written under: {BASE_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
