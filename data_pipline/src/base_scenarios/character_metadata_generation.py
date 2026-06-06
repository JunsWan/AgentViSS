import json
from pathlib import Path
from tqdm import tqdm

from src.models.qwen_vl import QwenVL_VLLM
from src.models.prompts import PromptGenerator
from src.config.paths import DATA_PIPELINE_ROOT, MODELS_ROOT

# =========================
# Parameters
# =========================
BATCH_SIZE = 10

INPUT_JSONL = Path(
    DATA_PIPELINE_ROOT / "valid_scenario" / "dialog_type_ds_cleaned.jsonl"
)

OUTPUT_ROOT = Path(
    DATA_PIPELINE_ROOT / "outputs" / "base_scenarios"
)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# =========================
# Initialization
# =========================
llm = QwenVL_VLLM(
    model_path=str(MODELS_ROOT / "Qwen3-VL-30B-A3B-Thinking"),
    gpu_memory_utilization=0.8,
    max_model_len=30000,
)

prompt_gen = PromptGenerator()
TASK_NAME = "baseinfo_edit"

# =========================
# Read records
# =========================
with open(INPUT_JSONL, "r", encoding="utf-8") as f:
    records = [json.loads(line) for line in f]

# =========================
# Batch inference
# =========================
batch_prompts = []
batch_images = []
batch_metas = []

def flush_batch():
    if not batch_prompts:
        return

    outputs = llm.response_batch(batch_prompts, batch_images)

    for out_text, meta in zip(outputs, batch_metas):
        if out_text is None:
            continue

        try:
            result_json = out_text
        except json.JSONDecodeError:
            print(f"[JSON ERROR] {meta['source_json']}")

        scenario_data = meta["scenario_data"]

        episode = scenario_data["episode"]
        scene = scenario_data["scene"]
        scenario = scenario_data["scenario"]

        out_dir = (
            OUTPUT_ROOT
            / str(episode)
            / f"scene{scene:02d}_scenario{scenario:02d}"
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        with open(out_dir / "baseinfo_edit.json", "w", encoding="utf-8") as f:
            json.dump(result_json, f, ensure_ascii=False, indent=2)

        # Optional metadata
        meta_out = {
            "episode" : episode,
            "scene" : scene,
            "scenario" : scenario,
            "characters" : scenario_data['characters'],
            "dialogue_type": meta["dialogue_type"],
            "character_roles": meta.get("character_roles"),
            "baseinfo_edit": out_text,
            "background": scenario_data['background'],
            "description": scenario_data['description'],
            "scenario_dialog": scenario_data['scenario_dialog'],
            "group_image": scenario_data["group_image"],
            "characters_bbox": scenario_data['characters_bbox'],
        }
        with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta_out, f, ensure_ascii=False, indent=2)

    batch_prompts.clear()
    batch_images.clear()
    batch_metas.clear()


# =========================
# Main loop
# =========================
for rec in tqdm(records, desc="BaseInfo Edit (batch)"):
    source_json_path = Path(rec["source_json"])
    if not source_json_path.exists():
        continue

    with open(source_json_path, "r", encoding="utf-8") as f:
        scenario_data = json.load(f)

    prompt_data = {
        "characters": scenario_data["characters"],
        "background": scenario_data.get("background", ""),
        "description": scenario_data.get("description", ""),
        "dialog": scenario_data.get("scenario_dialog", []),
    }

    prompt_text = prompt_gen.generate_prompt(
        task=TASK_NAME,
        data=prompt_data
    )

    images = []
    if "group_image" in scenario_data:
        images.append(scenario_data["group_image"])

    batch_prompts.append(prompt_text)
    batch_images.append(images)
    batch_metas.append({
        "source_json": str(source_json_path),
        "dialogue_type": rec["dialogue_type"],
        "character_roles": rec.get("character_roles"),
        "scenario_data": scenario_data,
        "dialogue_type": rec.get('dialogue_type')
    })

    if len(batch_prompts) >= BATCH_SIZE:
        flush_batch()

# Process remaining records
flush_batch()
