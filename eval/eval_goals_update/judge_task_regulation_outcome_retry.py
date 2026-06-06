import sys
from pathlib import Path

current_file_path = Path(__file__).resolve()
current_dir = current_file_path.parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import argparse

from judge_task_regulation_outcome import (
    InteractionTaskEvaluator,
    resolve_jobs,
)
from retry_eval_utils import retry_failed_or_missing


def main() -> None:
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
        help="Number of retry scenarios to evaluate concurrently. Use 20 to process 20 retry items in parallel.",
    )
    args = parser.parse_args()

    jobs = resolve_jobs(args.use_job_map)
    total_jobs = len(jobs)

    for index, (merged_dir, output_path) in enumerate(jobs, start=1):
        print(f"[JOB {index}/{total_jobs}] merged_dir={merged_dir}")
        print(f"[JOB {index}/{total_jobs}] output_path={output_path}")

        evaluator = InteractionTaskEvaluator(
            merged_dir=merged_dir,
            output_path=output_path,
        )
        retry_failed_or_missing(
            evaluator,
            task_name="regulation_outcome retry run",
            max_workers=args.max_workers,
        )


if __name__ == "__main__":
    main()
