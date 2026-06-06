from __future__ import annotations

from pathlib import Path
from typing import Dict, Any
import argparse
import json
import random
import sys

from src.configs.configs import (
    MULTI_MODELS, MULTIMODE_IMAGES_DIR, MULTI_LOGS_DIR, TEXT_LOGS_DIR, TEXT_WITH_EMOTION_IMAGES_DIR, TEXT_WITH_EMOTION_LOGS_DIR,
    MULTI_SYSTEM_PROMPT_PATH, MULTI_USER_PROMPT_PATH, TEXT_SYSTEM_PROMPT_PATH, TEXT_USER_PROMPT_PATH,
    TEXT_WITH_EMOTION_SYSTEM_PROMPT_PATH, TEXT_WITH_EMOTION_USER_PROMPT_PATH,
    LOCAL_MODELS
)
from src.core.scenario_loader import load_simulation_input
from src.core.simulation_state import SimulationState
from src.core.memory import MemoryLogger
from src.configs.configs import API_CONFIG_1, API_CONFIG_2
from src.llm.llm_client import LLMClient
from src.llm.llm_qwenvl import QwenVllm
from src.llm.llm_qwen3_5 import Qwen35Vllm
from src.llm.llm_Internvl import InternVllm
#from src.llm.llm_glm46v import GLM46VClient
from src.multimodal.image_composer import ImageComposer
from src.multimodal.remote_image_editor import RemoteImageEditor
from src.engine.social_simulation_engine import SocialSimulationEngine
from src.utils.file_utils import ensure_dir


def build_character_llms(characters: list[str], key: int, local_llm: Any, local_model: str) -> tuple[
    dict[str, str], dict[str, object]]:
    if not MULTI_MODELS or not isinstance(MULTI_MODELS, list):
        raise ValueError("configs.MULTI_MODELS must be a non-empty list, e.g. ['gpt-4.1-mini'].")

    rng = random.Random(0)

    api_cfg = API_CONFIG_1 if key == 0 else API_CONFIG_2 if key == 1 else None

    model_assignments: dict[str, str] = {}
    llms: dict[str, object] = {}

    for c in characters:
        if key in (0, 1):
            m = rng.choice(MULTI_MODELS)
            model_assignments[c] = m
            llms[c] = LLMClient(api_config=api_cfg, model=m)
        else:
            llms[c] = local_llm
            model_assignments[c] = local_model

    return model_assignments, llms


def build_local_llm(args):
    if args.key != -1:
        return None

    if not args.local_model:
        print("[ERROR] key=-1 means local model mode, but --local_model is not provided.")
        sys.exit(1)

    if args.local_model not in LOCAL_MODELS:
        print(f"[ERROR] Unknown local model name: {args.local_model}")
        print(f"[HINT] Available keys: {list(LOCAL_MODELS.keys())}")
        sys.exit(1)

    model_name = args.local_model
    model_path = LOCAL_MODELS[model_name]
    dtype = "auto"
    name_l = model_name.lower()

    if "intern" in name_l:
        local_llm = InternVllm(
            model_path=model_path,
            gpu_memory_utilization=0.95,
            dtype=dtype,
        )

    elif "qwen3_5" in name_l:
        local_llm = Qwen35Vllm(
            model_path=model_path,
            gpu_memory_utilization=0.95,
            dtype=dtype,
        )
    else:
        local_llm = QwenVllm(
            model_path=model_path,
            gpu_memory_utilization=0.95,
            dtype=dtype,
        )

    return local_llm


VALID_MODES = {"text_only", "text_with_emotion", "multimode"}


def _mode_paths(mode: str):
    if mode == "multimode":
        return MULTIMODE_IMAGES_DIR, MULTI_LOGS_DIR, MULTI_SYSTEM_PROMPT_PATH, MULTI_USER_PROMPT_PATH
    if mode == "text_with_emotion":
        return TEXT_WITH_EMOTION_IMAGES_DIR,TEXT_WITH_EMOTION_LOGS_DIR, TEXT_WITH_EMOTION_SYSTEM_PROMPT_PATH, TEXT_WITH_EMOTION_USER_PROMPT_PATH
    return None, TEXT_LOGS_DIR, TEXT_SYSTEM_PROMPT_PATH, TEXT_USER_PROMPT_PATH


def main(scenario: Dict, mode: str, editor: Any, local_llm: Any, local_model: str, key: int):
    image_dir, logs_dir, system_prompt_path, user_prompt_path = _mode_paths(mode)
    if mode == "multimode":
        ensure_dir(image_dir)
        ensure_dir(logs_dir)
        if key == -1:
            COLLAGES_DIR = image_dir / f"{local_model}_{local_model}" / f"{scenario['id']}_{local_model}_{local_model}" / "collages"
            ensure_dir(COLLAGES_DIR)
        else:
            COLLAGES_DIR = image_dir / f"{MULTI_MODELS[0]}_{MULTI_MODELS[1]}" / f"{scenario['id']}_{MULTI_MODELS[0]}_{MULTI_MODELS[1]}" / "collages"
            ensure_dir(COLLAGES_DIR)
    elif mode == "text_with_emotion":
        ensure_dir(image_dir)
        ensure_dir(logs_dir)
        if key == -1:
            COLLAGES_DIR = image_dir / f"{local_model}_{local_model}" / f"{scenario['id']}_{local_model}_{local_model}" / "collages"
            ensure_dir(COLLAGES_DIR)
        else:
            COLLAGES_DIR = image_dir / f"{MULTI_MODELS[0]}_{MULTI_MODELS[1]}" / f"{scenario['id']}_{MULTI_MODELS[0]}_{MULTI_MODELS[1]}" / "collages"
            ensure_dir(COLLAGES_DIR)
    else:
        ensure_dir(logs_dir)
        COLLAGES_DIR = None

    inp = load_simulation_input(scenario)
    state = SimulationState.from_input(inp)
    characters = state.characters

    model_assignments, llms = build_character_llms(characters, key, local_llm, local_model)
    print(f"Model assignments: {model_assignments}")

    # image collage
    composer = ImageComposer(out_dir=COLLAGES_DIR) if mode in ("multimode", "text_with_emotion") else None

    # memory
    memory = MemoryLogger(log_dir=logs_dir)

    engine = SocialSimulationEngine(
        llms=llms,
        composer=composer,
        editor=editor,
        system_prompt_path=system_prompt_path,
        user_prompt_path=user_prompt_path,
        memory=memory,
    )

    records = engine.run(state=state, mode=mode, max_rounds=15, IMAGES_DIR=image_dir, key=key, local_model=local_model)

    # Write final output file
    if key == -1:
        json_name = f"{inp.id}_{local_model}_{local_model}.json"
        final_json = (logs_dir / f"{local_model}_{local_model}" / json_name)
    else:
        json_name = f"{inp.id}_{MULTI_MODELS[0]}_{MULTI_MODELS[1]}.json"
        final_json = (logs_dir / f"{MULTI_MODELS[0]}_{MULTI_MODELS[1]}" / json_name)

    for rec in records:
        rec.setdefault("meta", {})
        rec["meta"]["model_assignments"] = model_assignments
        if mode == "text_with_emotion":
            rec["meta"]["caption_model_binding"] = "same_as_agent"
    memory.save_final_json(records, final_json)

    print(f"Saved logs to: {logs_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run multi-agent multimodal social simulation")
    parser.add_argument("--scenario_json", type=str, required=True,
                        help="Path to scenario json file (list of scenarios)")
    parser.add_argument("--completed_log", type=str, default="completed_ids.jsonl",
                        help="Path to completed scenario id log (jsonl)")
    parser.add_argument("--key", type=int, required=True, help="api_config")
    parser.add_argument("--local_model", type=str, help="local model path")
    parser.add_argument("--editor_url", type=str, default="",
                        help="Remote editor endpoint (used when multimodal)")
    parser.add_argument("--mode", type=str, choices=sorted(VALID_MODES), default=None,
                        help="Simulation mode: text_only, text_with_emotion, or multimode")
    return parser


def run_batch(args: argparse.Namespace):
    mode = args.mode
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode: {mode}")

    local_llm = build_local_llm(args)

    scenario_path = Path(args.scenario_json)
    completed_log_path = Path(args.completed_log)
    assert scenario_path.exists(), f"File not found: {scenario_path}"

    if mode in ("multimode", "text_with_emotion"):
        editor = RemoteImageEditor(endpoint=args.editor_url)
        print(f"[Editor] Using REMOTE editor: {args.editor_url} | mode={mode}")
    else:
        editor = None
        print("[Editor] Text-only mode: image editor disabled")

    with open(scenario_path, "r", encoding="utf-8") as f:
        scenarios = json.load(f)

    assert isinstance(scenarios, list), "Scenario JSON must be a list"

    print(f"✅ Loaded {len(scenarios)} scenarios from {scenario_path}")

    completed_ids = set()

    if completed_log_path.exists():
        with open(completed_log_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        obj = json.loads(line)
                        completed_ids.add(obj["id"])
                    except Exception:
                        continue

    print(f"Found {len(completed_ids)} completed scenarios")

    for idx, scenario in enumerate(scenarios, start=1):
        scenario_id = scenario.get("id")

        if scenario_id is None:
            print(f"⚠️ Scenario {idx} has no id, skipped")
            continue

        if scenario_id in completed_ids:
            print(f"⏭️  Skip completed scenario: {scenario_id}")
            continue

        print(
            f"\n🚀 Running scenario {idx}/{len(scenarios)} | id={scenario_id}"
        )

        try:
            main(scenario=scenario, mode=mode, editor=editor, local_llm=local_llm,
                 local_model=args.local_model, key=args.key)

            # =========================
            # Record completion
            # =========================
            with open(completed_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": scenario_id}, ensure_ascii=False) + "\n")

            completed_ids.add(scenario_id)

            print(f"✅ Finished scenario: {scenario_id}")

        except Exception as e:
            print(f"❌ Error in scenario {scenario_id}: {e}")
            import traceback

            traceback.print_exc()
            continue


if __name__ == "__main__":
    run_batch(build_parser().parse_args())
