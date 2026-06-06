from pathlib import Path

JUDGE_MODELS = [
    "gpt-5.4",
    "gemini-3.1-pro-preview",
    "qwen3.5-27b"
]
CONFIG_PATH = Path("eval/llm/llm_config.json")

judge_task_expression_characteristic_MERGED_DIR = Path(
    "examples/eval/jobs/expression_characteristic/input/low"
)
judge_task_expression_characteristic_output_path = Path(
    "outputs/eval/jobs/expression_characteristic/low_results.json"
)

judge_task_expression_characteristic_JOB_MAP = {
    Path("examples/eval/jobs/expression_characteristic/input/high"): Path(
        "outputs/eval/jobs/expression_characteristic/high_results.json"
    ),
    Path("examples/eval/jobs/expression_characteristic/input/low"): Path(
        "outputs/eval/jobs/expression_characteristic/low_results.json"
    ),
}


judge_task_regulation_outcome_MERGED_DIR = Path(
    "examples/eval/jobs/regulation_outcome/input/low"
)
judge_task_regulation_outcome_output_path = Path(
    "outputs/eval/jobs/regulation_outcome/low_results.json"
)

judge_task_regulation_outcome_JOB_MAP = {
    Path("examples/eval/jobs/regulation_outcome/input/high"): Path(
        "outputs/eval/jobs/regulation_outcome/high_results.json"
    ),
    Path("examples/eval/jobs/regulation_outcome/input/low"): Path(
        "outputs/eval/jobs/regulation_outcome/low_results.json"
    ),
}
