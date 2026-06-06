"""Character profile extraction and merge utilities."""



# ===== Character profile extraction =====

#!/usr/bin/env python3
# scene_info_analyzer_vllm_batch_fixed_list.py

import json
import re
import time
from typing import List, Optional, Tuple, Dict, Any, Union
from pydantic import BaseModel, Field
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from collections import defaultdict, Counter
import numpy as np
import os
import torch
# =========================
# Pydantic Models
# =========================

class DialogLine(BaseModel):
    role: str = Field(alias="character")
    content: str

class Scenario(BaseModel):
    scenario: int
    description: str
    characters: List[str]
    dialog: List[DialogLine]

class Scene(BaseModel):
    scene: int
    background: str = Field(alias="background_info")
    character_info: Optional[Dict[str, Any]] = None
    dialog: Optional[List[DialogLine]] = None
    scenarios: List[Scenario]

class CharacterInfo(BaseModel):
    characters: List[Dict[str, Optional[str]]]

class CharacterEmotionAction(BaseModel):
    characters: List[Dict[str, Optional[str]]]


# =========================
# JSON extraction repair
# =========================

def extract_think_and_final(text: str) -> Tuple[str, str]:
    if not text:
        return "", ""
    think_match = re.search(r"<think>(.*?)</think>", text, flags=re.S | re.I)
    final_match = re.search(r"<final>(.*?)</final>", text, flags=re.S | re.I)
    think = think_match.group(1).strip() if think_match else ""
    final = final_match.group(1).strip() if final_match else extract_first_braced_json(text) or text
    return think, final

def extract_first_braced_json(text: str) -> Optional[str]:
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start:end+1]
    return None

def repair_json_text(text: str) -> str:
    if not text:
        return text
    s = text.strip()
    s = s.replace("“", '"').replace("”", '"')
    s = s.replace("‘", "'").replace("’", "'")
    s = s.replace("'", '"')
    s = re.sub(r",\s*}", "}", s)
    s = re.sub(r",\s*]", "]", s)
    first_json = extract_first_braced_json(s)
    if first_json:
        s = first_json
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1:
        s = s[start:end+1]
    return s


# =========================
# Key normalization
# =========================

def normalize_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        new = {}
        for k, v in obj.items():
            nk = k
            if k == "character":
                nk = "role"
            new[nk] = normalize_keys(v)
        return new
    elif isinstance(obj, list):
        return [normalize_keys(i) for i in obj]
    else:
        return obj


# =========================
# vLLM wrapper
# =========================

class LocalChatLLM:
    def __init__(self, model_path: str,
                 tensor_parallel_size: int = 4,
                 dtype: str = "float16",
                 gpu_memory_utilization: float = 0.6,
                 max_num_seqs: int = 64,
                 temperature: float = 0.0,
                 top_p: float = 1.0,
                 max_tokens: int = 5000):

        print(f"[INFO] Loading model from {model_path} ...")

        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=tensor_parallel_size,
            dtype=dtype,
            gpu_memory_utilization=gpu_memory_utilization,
            max_num_seqs=max_num_seqs,
        )

        self.sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

    def chat(self, messages: List[Dict[str, str]]) -> str:
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        outputs = self.llm.generate([prompt], sampling_params=self.sampling_params)
        raw = outputs[0].outputs[0].text
        return raw.strip() if raw else ""

    def batch_chat(self, messages_list: List[List[Dict[str, str]]]) -> List[str]:
        prompts = [
            self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
            for msgs in messages_list
        ]
        outputs = self.llm.generate(prompts, sampling_params=self.sampling_params)

        results = []
        for out in outputs:
            text = out.outputs[0].text
            results.append(text.strip() if text else "")
        return results


# =========================
# Prompts
# =========================

CHARACTER_INFO_PROMPT = """
You are a professional film scene understanding assistant.
Analyze all characters in the scene and provide likely age, gender.

<think>
Explain your reasoning here.
</think>

<final>
Output a valid JSON object with format:
{
  "characters": [
    {"name": "Tom", "age": "35", "gender": "male"},
    ...
  ]
}
</final>
""".strip()

CHARACTER_EMOTION_ACTION_PROMPT = """
You are a professional film scene understanding assistant.
Analyze all characters in the scene and provide likely facial expression and physical action.

<think>
Explain your reasoning here.
</think>

<final>
Output a valid JSON object with format:
{
  "characters": [
    {"name": "Tom", "expression": "surprised", "action": "steps back"},
    ...
  ]
}
</final>
""".strip()


# =========================
# Character attribute aggregation
# =========================

def parse_age(age_str: str):
    """Parse age strings with ranges, early/mid/late, and around; ignore N/A."""
    if not age_str:
        return None

    s = age_str.lower().strip()

    # Skip invalid values.
    if s in ["n/a", "na", "-", "unknown", "none"]:
        return None

    # Numeric range such as 25-28.
    m = re.match(r"(\d+)\s*[-~–]\s*(\d+)", s)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        return (a + b) / 2

    # around 30
    m = re.match(r"around\s*(\d+)", s)
    if m:
        return float(m.group(1))

    # early/mid/late patterns
    m = re.match(r"(early|mid|late)\s*(\d+)", s)
    if m:
        base = float(m.group(2))
        stage = m.group(1)
        if stage == "early":
            return base + 1       # early 30s → 31
        elif stage == "mid":
            return base + 5       # mid 20s → 25
        elif stage == "late":
            return base + 8       # late 20s → 28

    # Plain numeric value.
    if re.match(r"^\d+$", s):
        return float(s)

    return None


def aggregate_character_attributes(all_results):
    """
    Aggregate age and gender for each character.
    Handles final values that are strings, dicts, or invalid objects.
    """

    bucket = defaultdict(lambda: {"ages": [], "genders": []})

    for item in all_results:

        final_info = item.get("basic_info", {}).get("final", {})

        # ------- Repair 1: if final is a string, try to parse it as JSON -------
        if isinstance(final_info, str):
            try:
                final_info = json.loads(final_info)
            except:
                # Skip this item if parsing fails.
                continue

        # ------- Repair 2: skip if final_info is not a dict -------
        if not isinstance(final_info, dict):
            continue

        # Extract the characters list.
        characters = final_info.get("characters", [])

        if not isinstance(characters, list):
            continue

        for ch in characters:
            if not isinstance(ch, dict):
                continue

            name = ch.get("name")
            if not name:
                continue

            # ---- Age ----
            raw_age = ch.get("age")
            age_val = parse_age(raw_age)
            if age_val is not None:
                bucket[name]["ages"].append(age_val)

            # ---- Gender ----
            gender = ch.get("gender")
            if gender:
                bucket[name]["genders"].append(gender)

    # ========== Final aggregate output ==========
    summary = {}

    for name, d in bucket.items():
        ages = d["ages"]
        genders = d["genders"]

        avg_age = round(float(np.mean(ages)), 2) if ages else None
        gender_mode = Counter(genders).most_common(1)[0][0] if genders else None

        summary[name] = {
            "age": avg_age,
            "gender": gender_mode,
            "age_samples": ages,
            "gender_samples": genders,
        }

    return summary

# =========================
# Main logic
# =========================
class LLMSceneAnalyzer:
    def __init__(self, llm: LocalChatLLM):
        self.llm = llm

    def safe_json_parse(self, s):
        try:
            return json.loads(s)
        except Exception:
            return s

    def _validate_scene_item(self, scene_item):
        try:
            return Scene.model_validate(scene_item)
        except:
            try:
                return Scene.model_validate(normalize_keys(scene_item))
            except Exception as e2:
                print("❌ Invalid scene:", e2)
                return None

    def analyze_file_to_json(self, input_path, output_path):
        with open(input_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        scenes = []
        if isinstance(raw, dict):
            raw = [raw]
        for item in raw:
            scene = self._validate_scene_item(item)
            if scene:
                scenes.append(scene)

        info_batch = []
        emo_batch = []
        meta = []

        for scene in scenes:
            for scenario in scene.scenarios:

                user_payload = {
                    "background": scene.background,
                    "description": scenario.description,
                    "characters": scenario.characters,
                    "dialog": [d.model_dump(by_alias=True) for d in scenario.dialog]
                }

                info_batch.append([
                    {"role": "system", "content": CHARACTER_INFO_PROMPT},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, indent=2)}
                ])

                emo_batch.append([
                    {"role": "system", "content": CHARACTER_EMOTION_ACTION_PROMPT},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, indent=2)}
                ])

                meta.append((scene, scenario))

        print(f"[INFO] Batch generating {len(info_batch)} info + emo prompts ...")

        info_raw_list = self.llm.batch_chat(info_batch)
        emo_raw_list = self.llm.batch_chat(emo_batch)

        all_results = []

        for i, (scene, scenario) in enumerate(meta):
            dialog_text = "\n".join([f'{d.role}: "{d.content}"' for d in scenario.dialog])

            info_raw = info_raw_list[i]
            emo_raw = emo_raw_list[i]

            info_think, info_final = extract_think_and_final(info_raw)
            emo_think, emo_final = extract_think_and_final(emo_raw)

            result = {
                "scene": scene.scene,
                "scenario": scenario.scenario,
                "background": scene.background,
                "description": scenario.description,
                "characters": scenario.characters,
                "dialog_text": dialog_text,

                "basic_info": {
                    "raw_output": info_raw,
                    "think": info_think,
                    "final": self.safe_json_parse(info_final),
                },

                "emotion_action": {
                    "raw_output": emo_raw,
                    "think": emo_think,
                    "final": self.safe_json_parse(emo_final),
                }
            }

            all_results.append(result)

        # ---- Aggregate age/gender across all characters ----
        summary = aggregate_character_attributes(all_results)

        output = {
            "scene_results": all_results,
            "character_summary": summary,
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

        print(f"[DONE] Saved → {output_path}")


# =========================
# __main__
# =========================


# ===== Character info merge =====

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from src.config.paths import DATA_PIPELINE_ROOT, DEFAULT_EPISODES


def _load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _is_valid_character(name: str) -> bool:
    if not isinstance(name, str):
        return False
    normalized = name.strip().lower()
    return bool(normalized) and normalized not in {"other info", "others", "info", "n/a", "none", "unknown"}


def _extract_clean_character_info(summary_entry: Dict[str, Any]) -> Dict[str, Any] | None:
    if not isinstance(summary_entry, dict):
        return None
    return {
        "age": summary_entry.get("age"),
        "gender": summary_entry.get("gender"),
    }


def _build_scene_index(character_data: Dict[str, Any]) -> Dict[Tuple[int, int], Dict[str, Any]]:
    scene_index = {}
    for item in character_data.get("scene_results", []):
        key = (item["scene"], item["scenario"])
        emotion_final = item.get("emotion_action", {}).get("final")
        if isinstance(emotion_final, str):
            try:
                emotion_final = json.loads(emotion_final)
            except Exception:
                emotion_final = None
        scene_index[key] = {
            "characters": item.get("characters", []),
            "emotion_action_final": emotion_final,
        }
    return scene_index


def merge_episode(character_file: Path, match_file: Path, output_file: Path) -> List[Dict[str, Any]]:
    character_data = _load_json(character_file)
    match_data = _load_json(match_file)

    scene_index = _build_scene_index(character_data)
    character_summary = character_data.get("character_summary", {})

    merged_data = []
    for item in match_data:
        key = (item["scene"], item["scenario"])
        new_item = item.copy()

        if key not in scene_index:
            print(f"[WARN] Missing character scene index for {key}")
            new_item["basic_info_final"] = {}
            new_item["emotion_action_final"] = None
            merged_data.append(new_item)
            continue

        scenario_chars = scene_index[key]["characters"]
        basic_info_final = {}
        for name in scenario_chars:
            if _is_valid_character(name) and name in character_summary:
                clean_info = _extract_clean_character_info(character_summary[name])
                if clean_info:
                    basic_info_final[name] = clean_info

        new_item["characters"] = scenario_chars
        new_item["basic_info_final"] = basic_info_final
        new_item["emotion_action_final"] = scene_index[key]["emotion_action_final"]
        merged_data.append(new_item)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(merged_data, f, indent=2, ensure_ascii=False)

    print(f"[OK] {output_file}")
    return merged_data


def batch_merge(
    base_dir: Path,
    episodes: Iterable[str] = DEFAULT_EPISODES,
    character_dir_name: str = "character_info",
    match_dir_name: str = "match",
    output_dir_name: str = "output",
) -> None:
    for episode in episodes:
        character_file = base_dir / character_dir_name / f"{episode}_character_info.json"
        match_file = base_dir / match_dir_name / f"{episode}_match_with_merge.json"
        output_file = base_dir / output_dir_name / f"{episode}_compared.json"

        if not character_file.exists() or not match_file.exists():
            print(f"[SKIP] {episode}: missing {character_file} or {match_file}")
            continue
        merge_episode(character_file, match_file, output_file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge character summaries into matched scenario records.")
    parser.add_argument(
        "--base-dir",
        default=str(DATA_PIPELINE_ROOT / "compared_script_subtitle" / "scenario_collection"),
    )
    parser.add_argument("--episodes", nargs="*", default=DEFAULT_EPISODES)
    args = parser.parse_args()

    batch_merge(base_dir=Path(args.base_dir), episodes=args.episodes)
