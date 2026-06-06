from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


def load_results(output_path: Path) -> List[Dict[str, Any]]:
    if not output_path.exists():
        return []

    data = json.loads(output_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a list in output file: {output_path}")

    return data


def is_error_result(result: Any) -> bool:
    return isinstance(result, dict) and result.get("error") is True


def record_has_error(record: Dict[str, Any]) -> bool:
    judge_views = record.get("judge_views", {})
    if not isinstance(judge_views, dict):
        return False

    for judge_view in judge_views.values():
        if not isinstance(judge_view, dict):
            continue

        if is_error_result(judge_view.get("result")):
            return True

    return False


def build_merged_file_map(merged_dir: Path) -> Dict[str, Path]:
    merged_files_by_id: Dict[str, Path] = {}

    for json_file in sorted(merged_dir.glob("*.json")):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        scenario_id = data.get("id")

        if not isinstance(scenario_id, str) or not scenario_id:
            raise ValueError(f"Missing valid 'id' in merged file: {json_file}")

        if scenario_id in merged_files_by_id:
            raise ValueError(
                f"Duplicate scenario id '{scenario_id}' found in merged dir: {merged_dir}"
            )

        merged_files_by_id[scenario_id] = json_file

    return merged_files_by_id


def build_preferred_results_by_id(
    all_results: List[Dict[str, Any]]
) -> Dict[str, Dict[str, Any]]:
    latest_results: Dict[str, Dict[str, Any]] = {}
    latest_success_results: Dict[str, Dict[str, Any]] = {}

    for record in all_results:
        scenario_id = record.get("id")
        if not isinstance(scenario_id, str) or not scenario_id:
            continue

        latest_results[scenario_id] = record
        if not record_has_error(record):
            latest_success_results[scenario_id] = record

    preferred_results: Dict[str, Dict[str, Any]] = {}
    for scenario_id, record in latest_results.items():
        preferred_results[scenario_id] = latest_success_results.get(
            scenario_id, record
        )

    return preferred_results


def collect_retry_targets(
    merged_files_by_id: Dict[str, Path],
    results_by_id: Dict[str, Dict[str, Any]],
) -> Tuple[List[str], List[str], List[str]]:
    error_ids: List[str] = []
    missing_ids: List[str] = []
    retry_ids: List[str] = []

    for scenario_id in merged_files_by_id:
        if scenario_id not in results_by_id:
            missing_ids.append(scenario_id)
            retry_ids.append(scenario_id)
            continue

        if record_has_error(results_by_id[scenario_id]):
            error_ids.append(scenario_id)
            retry_ids.append(scenario_id)

    return error_ids, missing_ids, retry_ids


def save_results(
    output_path: Path,
    merged_files_by_id: Dict[str, Path],
    results_by_id: Dict[str, Dict[str, Any]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    final_results: List[Dict[str, Any]] = []

    for scenario_id in merged_files_by_id:
        record = results_by_id.get(scenario_id)
        if record is not None:
            final_results.append(record)

    for scenario_id, record in results_by_id.items():
        if scenario_id not in merged_files_by_id:
            final_results.append(record)

    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(final_results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp_path.replace(output_path)


def retry_failed_or_missing(
    evaluator: Any,
    task_name: str,
    max_workers: int = 1,
) -> None:
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")

    merged_files_by_id = build_merged_file_map(evaluator.merged_dir)
    all_results = load_results(evaluator.output_path)
    results_by_id = build_preferred_results_by_id(all_results)

    error_ids, missing_ids, retry_ids = collect_retry_targets(
        merged_files_by_id,
        results_by_id,
    )

    print(f"[INFO] {task_name}")
    print(f"[INFO] Total merged files: {len(merged_files_by_id)}")
    print(f"[INFO] Existing distinct results: {len(results_by_id)}")
    print(f"[INFO] Error ids to retry: {len(error_ids)}")
    print(f"[INFO] Missing ids to retry: {len(missing_ids)}")

    if not retry_ids:
        print("[INFO] No failed or missing scenarios found.")
        return

    total_retry = len(retry_ids)
    active_workers = min(max_workers, total_retry)
    print(f"[INFO] Retrying {total_retry} scenarios with max_workers={active_workers}")

    if active_workers == 1:
        for index, scenario_id in enumerate(retry_ids, start=1):
            merged_json_path = merged_files_by_id[scenario_id]
            print(
                f"[Retry {index}/{total_retry}] Re-evaluating scenario: {scenario_id}"
            )

            result = evaluator.eval_single_file(merged_json_path)
            results_by_id[scenario_id] = result
            save_results(evaluator.output_path, merged_files_by_id, results_by_id)

            print(f"[OK] Saved retried result for scenario: {scenario_id}")
        return

    with ThreadPoolExecutor(max_workers=active_workers) as executor:
        for scenario_id in retry_ids:
            print(f"[Queue] Re-evaluating scenario: {scenario_id}")

        future_to_scenario_id = {
            executor.submit(
                evaluator.eval_single_file,
                merged_files_by_id[scenario_id],
            ): scenario_id
            for scenario_id in retry_ids
        }

        for index, future in enumerate(as_completed(future_to_scenario_id), start=1):
            scenario_id = future_to_scenario_id[future]

            try:
                result = future.result()
            except Exception as exc:
                print(
                    f"[ERROR] Failed retried scenario: {scenario_id} "
                    f"with error: {exc}"
                )
                raise

            results_by_id[scenario_id] = result
            save_results(evaluator.output_path, merged_files_by_id, results_by_id)
            print(
                f"[OK] Saved retried result for scenario: {scenario_id} "
                f"({index}/{total_retry})"
            )
