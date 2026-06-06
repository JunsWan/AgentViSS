from openai import OpenAI
import json
import os
import time
from tqdm import tqdm

from src.models.prompts import PromptGenerator
from src.config.paths import DATA_PIPELINE_ROOT


# ===============================
# Config
# ===============================
VALID_SCENARIOS = str(DATA_PIPELINE_ROOT / "valid_scenario/high_quality_scenarios_index.json")
OUTPUT_PATH = str(DATA_PIPELINE_ROOT / "valid_scenario/dialog_type_ds.jsonl")
TASK = 'dialog_type'

# Start index, 0-based.
START_IDX = 0

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "")


# ===============================
# Utils
# ===============================
def safe_parse_json(text: str):
    """
    Extract JSON from model output, with or without thinking text.
    """
    if not text:
        return None

    think_end = text.rfind("</think>")
    if think_end == -1:
        start = text.find("{")
    else:
        start = text.find("{", think_end)

    if start == -1:
        return None

    end = text.rfind("}")
    if end == -1 or end < start:
        return None

    json_str = text[start:end + 1].strip()

    try:
        return json.loads(json_str)
    except Exception:
        return None


def append_jsonl(path: str, data: dict):
    """
    Append one JSONL record.
    """
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def count_existing_lines(path: str) -> int:
    """
    If the output file exists, use the existing line count as the resume point.
    """
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


# ===============================
# Main
# ===============================
def main():
    prompt_gen = PromptGenerator()
    if not DEEPSEEK_API_KEY:
        raise RuntimeError("DEEPSEEK_API_KEY is required for dialog_type_ds.py")

    client = OpenAI(
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
    )

    with open(VALID_SCENARIOS, 'r', encoding='utf-8') as f:
        index_data = json.load(f)

    # Auto-resume if the output file already exists.
    existing = count_existing_lines(OUTPUT_PATH)
    start_idx = max(START_IDX, existing)

    print(f"[INFO] Total scenarios: {len(index_data)}")
    print(f"[INFO] Starting from index: {start_idx}")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    for idx in tqdm(range(start_idx, len(index_data)), desc="Classifying (DeepSeek API)"):
        item = index_data[idx]
        scenario_json_path = item["json_path"]

        try:
            with open(scenario_json_path, 'r', encoding='utf-8') as f:
                scenario_data = json.load(f)

            characters = scenario_data["characters"]
            scenario_dialog = scenario_data["scenario_dialog"]

            prompt = prompt_gen.generate_prompt(
                task=TASK,
                data={"characters": characters,
                    "scenario_dialog": scenario_dialog}
            )

            response = client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a dialogue analysis expert. "
                            "Follow the user's instructions strictly. "
                            "Output JSON only."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.6,
                stream=False
            )

            raw_output = response.choices[0].message.content.strip()
            parsed = safe_parse_json(raw_output) or {}

            result_entry = {
                "index": idx,
                "episode": scenario_data.get("episode"),
                "scene": scenario_data.get("scene"),
                "scenario": scenario_data.get("scenario"),
                "characters": scenario_data.get("characters", []),
                "dialogue_type": parsed.get("dialogue_type", ""),
                "character_roles": parsed.get("character_roles", {}),
                "confidence": parsed.get("confidence", 0.0),
                "justification": parsed.get("justification", ""),
                "source_json": scenario_json_path
            }

        except Exception as e:
            # A single failed sample should not stop the full run.
            result_entry = {
                "index": idx,
                "error": str(e),
                "source_json": scenario_json_path
            }

        # Persist immediately.
        append_jsonl(OUTPUT_PATH, result_entry)

        # Avoid rate limits.
        time.sleep(0.1)

    print("[DONE] All scenarios processed.")


if __name__ == "__main__":
    main()
