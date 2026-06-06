from pathlib import Path
from typing import Union
import os


SOCIALSIM_ROOT = Path(__file__).resolve().parents[3]
DATA_PIPELINE_ROOT = SOCIALSIM_ROOT / "data_pipline"
BENCHMARKS_ROOT = SOCIALSIM_ROOT / "benchmarks"
MODELS_ROOT = SOCIALSIM_ROOT / "models"
DATA_PIPELINE_ASSETS_ROOT = DATA_PIPELINE_ROOT / "assets"

BASE_SCENARIOS_ROOT = BENCHMARKS_ROOT / "base_scenarios"
DEFAULT_BASE_SCENARIOS_ROOT = BASE_SCENARIOS_ROOT / os.getenv(
    "DATA_PIPELINE_SCENARIO_COLLECTION",
    "scenario_collection",
)
BENCHMARK_DATASET_ROOT = BENCHMARKS_ROOT / os.getenv(
    "DATA_PIPELINE_BENCHMARK_DIR",
    "benchmark_dataset",
)
FINAL_BENCH_JSON = BENCHMARK_DATASET_ROOT / "data.json"

DEFAULT_EPISODES = [
    "101",
    "102",
    "103",
    "104",
    "105",
    "106",
    "107",
    "110",
    "111",
    "112",
    "113",
    "114",
    "115",
    "116",
    "119",
    "120",
    "121",
    "123",
    "124",
]


PathLike = Union[str, Path]


def resolve_benchmarks_path(path_value: PathLike) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return BENCHMARKS_ROOT / path


def as_benchmarks_relative(path_value: PathLike) -> str:
    path = Path(path_value)
    if not path.is_absolute():
        return path.as_posix()

    try:
        return path.relative_to(BENCHMARKS_ROOT).as_posix()
    except ValueError:
        return path.as_posix()
