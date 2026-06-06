import sys
from pathlib import Path

current_file_path = Path(__file__).resolve()
current_dir = current_file_path.parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import json
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Optional

from jinja2 import Environment, FileSystemLoader

from config.dir_config import (
    CONFIG_PATH,
    JUDGE_MODELS,
    judge_task_expression_characteristic_JOB_MAP,
    judge_task_expression_characteristic_MERGED_DIR,
    judge_task_expression_characteristic_output_path,
)
from utils.formatter import Formatter
from utils.interview_agent import AgentInterviewer, copy_parse_info


def resolve_jobs(use_job_map: str) -> list[tuple[Path, Path]]:
    if use_job_map not in {"yes", "no"}:
        raise ValueError("use_job_map must be 'yes' or 'no'")

    if use_job_map == "yes":
        return list(judge_task_expression_characteristic_JOB_MAP.items())

    return [(
        judge_task_expression_characteristic_MERGED_DIR,
        judge_task_expression_characteristic_output_path,
    )]


class RoleTaskEvaluator:

    def __init__(
        self,
        merged_dir: Optional[str | Path] = None,
        output_path: Optional[str | Path] = None,
    ):
        self.config_path = CONFIG_PATH

        prompt_templates_path = project_root / "prompt_templates"
        self.env = Environment(
            loader=FileSystemLoader(str(prompt_templates_path)),
            autoescape=False,
        )

        user_template_name = (
            "judge_task_expression_characteristic_user_prompt.jinja2"
        )
        system_template_name = (
            "judge_task_expression_characteristic_system_prompt.jinja2"
        )

        self.user_template = self.env.get_template(user_template_name)
        self.system_prompt = self.env.get_template(system_template_name).render()

        self.merged_dir = Path(merged_dir) if merged_dir is not None else (
            judge_task_expression_characteristic_MERGED_DIR
        )
        self.output_path = Path(output_path) if output_path is not None else (
            judge_task_expression_characteristic_output_path
        )

    def _build_interviewer(self) -> AgentInterviewer:
        return AgentInterviewer(config_file=self.config_path)

    def _save_results(self, all_results: list[Dict[str, Any]]) -> None:
        sorted_results = sorted(all_results, key=lambda item: item["id"])
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(sorted_results, f, ensure_ascii=False, indent=2)

    def eval_single_file(self, merged_json_path: Path) -> Dict[str, Any]:
        interviewer = self._build_interviewer()

        with open(merged_json_path, "r", encoding="utf-8") as f:
            merged = json.load(f)

        scenario_id = merged["id"]
        model_assignments = merged["model_assignments"]
        role_play_evidence = merged.get("role_play_evidence", [])
        dialogue_evidence = Formatter.build_scene_evidence_with_thought_and_emotion(
            role_play_evidence
        )
        goals = merged["goals"]
        description = merged.get("description", "")
        goals_block = Formatter.format_expression_characteristic_block(goals)
        question_prompt = self.user_template.render(
            description=description,
            dialogue_evidence=dialogue_evidence,
            goals_block=goals_block,
        )

        judge_views = {}

        for judge_model in JUDGE_MODELS:
            judge_result = interviewer.safe_interview(
                agent_name=judge_model,
                interview_system_prompt=self.system_prompt,
                question_prompt=question_prompt,
            )

            judge_views[judge_model] = {
                "judge_model": judge_model,
                "result": judge_result,
                "parse_info": copy_parse_info(interviewer.last_parse_info),
            }

        return {
            "id": scenario_id,
            "model_assignments": model_assignments,
            "judge_views": judge_views,
        }

    def run(self, max_workers: int = 1):
        if not self.merged_dir.exists():
            raise FileNotFoundError(
                f"Merged directory does not exist: {self.merged_dir}"
            )
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")

        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        if self.output_path.exists():
            with open(self.output_path, "r", encoding="utf-8") as f:
                all_results = json.load(f)
        else:
            all_results = []

        processed_ids = {item["id"] for item in all_results}
        pending_files = [
            json_file
            for json_file in sorted(self.merged_dir.glob("*.json"))
            if json_file.stem not in processed_ids
        ]

        if not pending_files:
            print(f"[SKIP] No pending scenarios in: {self.merged_dir}")
            return

        total_pending = len(pending_files)
        active_workers = min(max_workers, total_pending)
        print(
            f"[INFO] Processing {total_pending} pending scenarios "
            f"with max_workers={active_workers}"
        )

        if active_workers == 1:
            for index, json_file in enumerate(pending_files, start=1):
                result = self.eval_single_file(json_file)
                all_results.append(result)
                processed_ids.add(result["id"])
                self._save_results(all_results)
                print(
                    f"[OK] Saved result for scenario: {result['id']} "
                    f"({index}/{total_pending})"
                )
            return

        with ThreadPoolExecutor(max_workers=active_workers) as executor:
            future_to_file = {
                executor.submit(self.eval_single_file, json_file): json_file
                for json_file in pending_files
            }

            for index, future in enumerate(as_completed(future_to_file), start=1):
                json_file = future_to_file[future]

                try:
                    result = future.result()
                except Exception as exc:
                    print(
                        f"[ERROR] Failed scenario: {json_file.stem} "
                        f"with error: {exc}"
                    )
                    raise

                all_results.append(result)
                processed_ids.add(result["id"])
                self._save_results(all_results)
                print(
                    f"[OK] Saved result for scenario: {result['id']} "
                    f"({index}/{total_pending})"
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--use_job_map",
        choices=["yes", "no"],
        default="no",
        help="Run all merged-dir/output-path pairs from dir_config when set to 'yes'.",
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=1,
        help="Number of scenarios to evaluate concurrently. Use 20 to process 20 items in parallel.",
    )
    args = parser.parse_args()

    jobs = resolve_jobs(args.use_job_map)
    total_jobs = len(jobs)

    for index, (merged_dir, output_path) in enumerate(jobs, start=1):
        print(f"[JOB {index}/{total_jobs}] merged_dir={merged_dir}")
        print(f"[JOB {index}/{total_jobs}] output_path={output_path}")

        evaluator = RoleTaskEvaluator(
            merged_dir=merged_dir,
            output_path=output_path,
        )
        evaluator.run(max_workers=args.max_workers)


if __name__ == "__main__":
    main()
