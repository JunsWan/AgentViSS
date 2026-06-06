import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.llm.llm_client import LLMClient
from src.agents.agent_builder import build_goal_evaluate_prompt
from src.configs.configs import GOAL_EVALUATE_PROMPT_PATH, API_CONFIG_1
from src.utils.json_utils import load_json, dump_json
from src.agents.schemas import EVAL_GOAL_COMPLETION_SCHEMA

SYSTEM_PROMPT = "You are an impartial evaluator for a multi-agent social simulation benchmark."


def parse_agents_from_filename(file_path: Path, sample_id: str) -> List[str]:
    """
    Expect filename like: {id}_{agent1}_{agent2}.json
    Robust to id containing underscores.
    """
    stem = file_path.stem
    prefix = sample_id + "_"
    if not stem.startswith(prefix):
        return []

    rest = stem[len(prefix):]
    parts = rest.split("_")

    if len(parts) == 2:
        return parts
    if len(parts) > 2:
        return [parts[0], "_".join(parts[1:])]
    return []


def extract_final_dialog_history(log_data: Any) -> Optional[List[Dict[str, Any]]]:
    """Use the last turn's dialog_history as the full dialogue."""
    if not isinstance(log_data, list) or len(log_data) == 0:
        return None
    last_turn = log_data[-1]
    dh = last_turn.get("dialog_history")
    return dh if isinstance(dh, list) else None


def extract_model_assignments(log_data: Any) -> Dict[str, str]:
    if not isinstance(log_data, list) or len(log_data) == 0:
        return {}
    last_turn = log_data[-1]
    meta = last_turn.get("meta", {})
    ma = meta.get("model_assignments", {})
    return ma if isinstance(ma, dict) else {}


def find_matching_log_files(log_dir: Path, sample_id: str) -> List[Path]:
    return sorted(log_dir.glob(f"{sample_id}_*.json"))

def eval_list_to_dict(
    obj: Any,
    *,
    characters: List[str] | None = None,
    goals: Dict[str, str] | None = None,
    fill_missing: bool = True,
) -> Dict[str, Any]:
    if isinstance(obj, dict) and "results" in obj and isinstance(obj["results"], list):
        items = obj["results"]  # tolerate wrapped format
    elif isinstance(obj, list):
        items = obj
    else:
        return obj if isinstance(obj, dict) else {"_raw": obj}

    out: Dict[str, Any] = {}
    for it in items:
        if not isinstance(it, dict):
            continue
        c = it.get("character")
        if not c:
            continue
        out[str(c)] = {
            "goal": it.get("goal", ""),
            "status": it.get("status", ""),
            "confidence": it.get("confidence", 0.0),
            "concise_evidence": it.get("concise_evidence", ""),
        }

    # Optional: ensure every input character has an entry
    if fill_missing and characters:
        goals = goals or {}
        for c in characters:
            if c not in out:
                out[c] = {
                    "goal": goals.get(c, ""),
                    "status": "Not Achieve",
                    "confidence": 0.0,
                    "concise_evidence": "No sufficient evidence in the dialogue.",
                }
    return out

def call_evaluator(
    llm: LLMClient,
    background: str,
    description: str,
    characters: List[str],
    dialog_history: List[Dict[str, Any]],
    goals: Dict[str, str],
) -> Dict[str, Any]:
    prompt = build_goal_evaluate_prompt(
        template_path=GOAL_EVALUATE_PROMPT_PATH,
        background=background or "",
        description=description or "",
        characters=characters or [],
        dialog_history=dialog_history or [],
        goals=goals or {},
    )

    raw = llm(
        system_prompt=SYSTEM_PROMPT,
        text=prompt,
        images=None,
        response_schema=None,
        max_tokens=4000,
        temp=0.2,
    )

    parsed = json.loads(raw) if isinstance(raw, str) else raw
    evaluate_dict = eval_list_to_dict(parsed, characters=characters, goals=goals)
    return evaluate_dict


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def count_jsonl_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate goal completion for each simulation log matching benchmark ids. Incremental append to output JSONL."
    )
    parser.add_argument("--benchmark_json", type=str, required=True)
    parser.add_argument("--multi_logs_dir", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True,
                        help="Output JSONL file path (recommended). Each line is one result.")
    parser.add_argument("--summary_json", type=str, default="",
                        help="Optional summary JSON path. If provided, write a final summary JSON after processing.")
    parser.add_argument("--resume", action="store_true",
                        help="If set, will skip writing duplicates when resuming (best-effort).")
    args = parser.parse_args()

    benchmark_json = Path(args.benchmark_json)
    multi_logs_dir = Path(args.multi_logs_dir)
    output_path = Path(args.output_json)
    summary_path = Path(args.summary_json) if args.summary_json else None

    if not benchmark_json.exists():
        raise FileNotFoundError(f"benchmark_json not found: {benchmark_json}")
    if not multi_logs_dir.exists():
        raise FileNotFoundError(f"multi_logs_dir not found: {multi_logs_dir}")

    benchmark_data = load_json(benchmark_json)
    if not isinstance(benchmark_data, list):
        raise ValueError("benchmark_json must contain a list of scenario dicts.")

    llm = LLMClient(
        model="gemini-2.5-pro",
        api_config=API_CONFIG_1,
    )

    # -------- resume: build a set of (id, log_file_name) already written (best-effort) --------
    seen = set()
    if args.resume and output_path.exists():
        with output_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    seen.add((rec.get("id"), Path(rec.get("log_file", "")).name))
                except Exception:
                    # ignore broken line
                    pass

    num_written = count_jsonl_lines(output_path)
    print(f"[Start] output={output_path} existing_lines={num_written} resume={args.resume}")

    missing_ids: List[str] = []
    num_errors = 0
    num_success = 0

    for idx, item in enumerate(benchmark_data, 1):
        sample_id = item.get("id")
        if not sample_id:
            print(f"[Skip] Missing id at index {idx-1}")
            continue

        characters = item.get("character", [])
        if not isinstance(characters, list):
            characters = []

        background = item.get("background", "") or ""
        description = item.get("description", "") or ""
        goals = item.get("goals", {}) or {}
        if not isinstance(goals, dict):
            goals = {}

        log_files = find_matching_log_files(multi_logs_dir, sample_id)
        if not log_files:
            missing_ids.append(sample_id)
            print(f"[Missing] No multi_log found for id={sample_id}")
            continue

        for lf in log_files:
            # resume skip
            key = (sample_id, lf.name)
            if args.resume and key in seen:
                print(f"[Skip-resume] {sample_id} | log={lf.name}")
                continue

            try:
                log_data = load_json(lf)
                dialog_history = extract_final_dialog_history(log_data)
                if dialog_history is None:
                    raise ValueError("No dialog_history in last turn")

                model_assignments = extract_model_assignments(log_data)
                agents = parse_agents_from_filename(lf, sample_id)

                evaluate_output = call_evaluator(
                    llm=llm,
                    background=background,
                    description=description,
                    characters=characters,
                    dialog_history=dialog_history,
                    goals=goals,
                )

                record = {
                    "id": sample_id,
                    "agents": agents,
                    "characters": characters,
                    "model_assignments": model_assignments,
                    "evaluate_output": evaluate_output,
                    "log_file": str(lf),
                }

                # ✅ incremental append (one record per line)
                append_jsonl(output_path, record)
                num_success += 1
                if args.resume:
                    seen.add(key)

                print(f"[OK] {sample_id} | agents={agents} | log={lf.name} | appended")

            except Exception as e:
                num_errors += 1
                err_rec = {
                    "id": sample_id,
                    "log_file": str(lf),
                    "error": repr(e),
                }
                append_jsonl(output_path, err_rec)  # ✅ also append errors (optional but useful)
                print(f"[Error] id={sample_id} file={lf.name} err={repr(e)}")
                continue  # next log file

    # optional summary json
    if summary_path is not None:
        summary = {
            "benchmark_json": str(benchmark_json),
            "multi_logs_dir": str(multi_logs_dir),
            "output_jsonl": str(output_path),
            "num_scenarios": len(benchmark_data),
            "num_success_records": num_success,
            "num_error_records": num_errors,
            "missing_ids": missing_ids,
        }
        dump_json(summary, summary_path)
        print(f"[Summary] saved to {summary_path}")

    print("=" * 60)
    print(f"Done. appended_success={num_success} appended_errors={num_errors} missing_ids={len(missing_ids)}")


if __name__ == "__main__":
    main()
