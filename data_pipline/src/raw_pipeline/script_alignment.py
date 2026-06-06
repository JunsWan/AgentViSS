"""Script scenario splitting and subtitle alignment utilities."""



# ===== Simple chat client =====

from openai import OpenAI

class APIModelAdaptor:
    def __init__(self, api_config):
        self.client = OpenAI(api_key=api_config["key"], base_url=api_config["url"])

    def generate_response(self, model: str, prompt: str):
        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        # The output is in choices[0].message.content.
        return response.choices[0].message.content


# ===== Script scenario splitting =====

import argparse
import json
import os
import re
from pathlib import Path

from tqdm import tqdm

from ..models.prompts import PromptGenerator
from ..config.api import API_CONFIG


MODEL_NAME = "gpt-4o"
TEMPLATE_TASK = "scene_devision"


def safe_json_loads(text: str):
    """Parse model JSON output, including double-encoded JSON."""
    if not text:
        return []
    text = text.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, str):
            obj = json.loads(obj)
        return obj
    except json.JSONDecodeError:
        pass

    match = re.search(r"(\[\s*\{.*\}\s*\])", text, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(1))
            if isinstance(obj, str):
                obj = json.loads(obj)
            return obj
        except Exception:
            pass

    print("JSON parse failed, raw prefix:\n", text[:200])
    return text


def run_scene_division(
    input_dir: str | Path,
    output_dir: str | Path,
    api_config: dict = API_CONFIG,
    model_name: str = MODEL_NAME,
    template_task: str = TEMPLATE_TASK,
    templates_dir: str = "../prompt_templates",
) -> None:
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    adaptor = APIModelAdaptor(api_config)
    prompt_gen = PromptGenerator(templates_dir=templates_dir)

    files = [f for f in sorted(os.listdir(input_dir)) if f.endswith(".json")]
    print(f"Found {len(files)} script files.")

    for file_name in tqdm(files, desc="Dividing scenes", position=0):
        in_path = input_dir / file_name
        out_path = output_dir / file_name

        with open(in_path, "r", encoding="utf-8") as f:
            scenes = json.load(f)

        for scene in tqdm(scenes, desc=f"{file_name} scenes", position=1, leave=False):
            prompt = prompt_gen.generate_prompt(
                task=template_task,
                data={"scene": json.dumps(scene, ensure_ascii=False, indent=2)},
            )
            response_text = adaptor.generate_response(model_name, prompt)
            scene["scenarios"] = safe_json_loads(response_text)

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(scenes, f, ensure_ascii=False, indent=2)

    print("Scene division complete.")


def main() -> None:
    project_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Split scene scripts into scenarios with an LLM.")
    parser.add_argument(
        "--input-dir",
        default=str(project_root / "row_data" / "script" / "raw_scripts"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "row_data" / "script" / "scenario_scripts"),
    )
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--templates-dir", default="../prompt_templates")
    args = parser.parse_args()

    run_scene_division(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        model_name=args.model,
        templates_dir=args.templates_dir,
    )


# ===== Subtitle candidate matching =====

import os
import json
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util
from rank_bm25 import BM25Okapi


# ============================================================
# Helper: build ASR sliding windows with adaptive window_size
# ============================================================
def build_asr_windows(asr_segments, window_size):
    """
    Build ASR sliding windows according to window_size.
    """
    windows = []
    if window_size <= 0 or window_size > len(asr_segments):
        return windows

    for i in range(0, len(asr_segments) - window_size + 1):
        chunk = " ".join(seg["text"] for seg in asr_segments[i:i + window_size])
        sentences = [seg["text"] for seg in asr_segments[i:i + window_size]]
        windows.append({
            "text": chunk,
            "sentence": sentences,
            "start": asr_segments[i]["start"],
            "end": asr_segments[i + window_size - 1]["end"]
        })
    return windows


# ============================================================
# Single-episode matching; embedding model is passed in externally
# ============================================================
def match_one_episode(
    scene_file,
    asr_file,
    output_file,
    model,
    alpha=0.8,
    top_k=5,
    min_dialog_len=5,
    min_window=6,
    max_window=20,
):
    """
    Match all scenarios for one episode.
    """

    with open(scene_file, "r", encoding="utf-8") as f:
        scenes = json.load(f)

    with open(asr_file, "r", encoding="utf-8") as f:
        asr_data = json.load(f)

    asr_segments = [s for s in asr_data["segments"] if s["text"].strip()]
    results = []

    for scene in tqdm(scenes, desc=f"Matching {os.path.basename(scene_file)}"):
        scene_id = scene.get("scene")

        for scenario in scene.get("scenarios", []):
            scenario_id = scenario.get("scenario")
            description = scenario.get("description", "")
            characters = scenario.get("characters", [])

            dialog_texts = [
                d["content"] for d in scenario.get("dialog", [])
                if d.get("content")
            ]

            # --------------------------------------------------
            # 1) Skip scenarios whose dialogue is too short.
            # --------------------------------------------------
            if len(dialog_texts) < min_dialog_len:
                continue

            scenario_text = " ".join(dialog_texts)

            # --------------------------------------------------
            # 2) Adaptive window_size with lower and upper bounds.
            # --------------------------------------------------
            window_size = len(dialog_texts)
            window_size = max(min_window, min(window_size, max_window))

            window_texts = build_asr_windows(asr_segments, window_size)
            if not window_texts:
                continue

            # --------------------------------------------------
            # 3️⃣ Embedding + BM25
            # --------------------------------------------------
            window_embs = model.encode(
                [w["text"] for w in window_texts],
                normalize_embeddings=True
            )

            tokenized_corpus = [w["text"].lower().split() for w in window_texts]
            bm25 = BM25Okapi(tokenized_corpus)

            scenario_emb = model.encode(
                scenario_text,
                normalize_embeddings=True
            )

            semantic_sims = util.cos_sim(
                scenario_emb, window_embs
            )[0].cpu().numpy()

            bm25_scores = bm25.get_scores(
                scenario_text.lower().split()
            )
            bm25_scores = np.array(bm25_scores)

            # BM25 normalization.
            if np.ptp(bm25_scores) > 1e-9:
                bm25_scores = (bm25_scores - bm25_scores.min()) / np.ptp(bm25_scores)
            else:
                bm25_scores = np.zeros_like(bm25_scores)

            # --------------------------------------------------
            # 4) Combined scoring.
            # --------------------------------------------------
            combined_scores = alpha * semantic_sims + (1 - alpha) * bm25_scores

            top_idx = np.argsort(combined_scores)[-top_k:][::-1]
            top_matches = []

            for rank, idx in enumerate(top_idx, start=1):
                w = window_texts[idx]
                top_matches.append({
                    "rank": rank,
                    "start_time": w["start"],
                    "end_time": w["end"],
                    "semantic_sim": float(semantic_sims[idx]),
                    "bm25_sim": float(bm25_scores[idx]),
                    "combined_sim": float(combined_scores[idx]),
                    "matched_text": w["text"],
                    "matched_dialog": w["sentence"]
                })

            results.append({
                "scene": scene_id,
                "scenario": scenario_id,
                "characters": characters,
                "description": description,
                "dialog_count": len(dialog_texts),
                "scenario_dialog" : scenario.get("dialog", []),
                "scenario_text": scenario_text,
                "adaptive_window_size": window_size,
                "top_matches": top_matches
            })

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"💾 Saved: {output_file}")


# ============================================================
# Batch-process multiple episodes while loading the model only once
# ============================================================
def batch_match_scenarios_with_bm25(
    scene_dir,
    asr_dir,
    output_dir,
    embed_model_path,
    alpha=0.8,
    top_k=5,
    episode_list=None
):
    if episode_list is None:
        episode_list = sorted([
            f.replace(".json", "")
            for f in os.listdir(scene_dir)
            if f.endswith(".json")
        ])

    # Support sentence_transformers subdirectories.
    if (not os.path.exists(f"{embed_model_path}/config.json")
        and os.path.exists(f"{embed_model_path}/sentence_transformers")):
        embed_model_path = f"{embed_model_path}/sentence_transformers"

    print(f"\n🔥 Loading embedding model ONCE:\n{embed_model_path}\n")
    model = SentenceTransformer(embed_model_path)

    os.makedirs(output_dir, exist_ok=True)

    for ep in episode_list:
        scene_file = os.path.join(scene_dir, f"{ep}.json")
        asr_file = os.path.join(asr_dir, f"{ep}.json")
        output_file = os.path.join(output_dir, f"{ep}_matched.json")

        if not os.path.exists(scene_file) or not os.path.exists(asr_file):
            print(f"❌ Missing files for episode {ep}, skipped.")
            continue

        print(f"\n==============================")
        print(f"▶ Episode {ep}")
        print(f"==============================")

        match_one_episode(
            scene_file=scene_file,
            asr_file=asr_file,
            output_file=output_file,
            model=model,
            alpha=alpha,
            top_k=top_k
        )


# ============================================================
# Entry point
# ============================================================


# ===== LLM alignment check =====

import os
import json
import ast
import re
from tqdm import tqdm
from ..models.prompts import PromptGenerator
from ..config.api import API_CONFIG


def safe_parse_json(text: str):
    """
    Try to parse LLM output text into a Python dictionary.
    Supports:
      1. Standard JSON
      2. Python-style dicts with True/False/None
      3. Escaped content or a leading json marker
    """
    if not text or not isinstance(text, str):
        return None

    # ==== Pre-clean LLM-generated code-block prefixes ====
    text = text.strip()
    text = re.sub(r"^```(json|JSON)?", "", text)  # Starts with ```json.
    text = re.sub(r"^(json|JSON)\s*", "", text)   # Starts with json\n.
    text = text.strip("`").strip()

    # ==== If the outer layer is quoted JSON ====
    if text.startswith('"') and text.endswith('"'):
        try:
            text = json.loads(text)
        except Exception:
            pass

    # ==== Normalize Python-style values to JSON values ====
    fixed = re.sub(r"\bTrue\b", "true", text)
    fixed = re.sub(r"\bFalse\b", "false", fixed)
    fixed = re.sub(r"\bNone\b", "null", fixed)

    # ==== 1) Try standard JSON parsing ====
    try:
        return json.loads(fixed)
    except Exception:
        pass

    # ==== 2) Try Python dict syntax ====
    try:
        return ast.literal_eval(text)
    except Exception:
        pass

    # ==== 3) Remove newlines and try again ====
    try:
        return json.loads(text.replace("\n", "").replace("'", '"'))
    except Exception:
        pass

    return text  # Return the raw text as the final fallback.

def run_llm_alignment_check(
        input_json: str,
        output_json: str,
        api_config: dict,
        model_name: str,
        prompt_task: str = "check_compare",
        templates_dir: str = "../prompt_temple",
        temperature: float = 0.0
):
    """
    Second-pass LLM alignment check.
    Read first-pass matches, run semantic verification with an LLM, and write final JSON.

    Args:
        input_json (str): First-pass match file path with scenario_dialog and top_matches.
        output_json (str): Output path for checked results.
        api_config (dict): API configuration such as {"key": "...", "url": "..."}.
        model_name (str): LLM name, such as "gpt-4o-mini".
        prompt_task (str): Prompt template task name; defaults to check_compare.
        templates_dir (str): Directory containing prompt templates.
        temperature (float): Sampling temperature; defaults to 0.0 for deterministic output.

    Returns:
        list: All checked results.
    """

    # Initialize components.
    adaptor = APIModelAdaptor(api_config)
    prompt_gen = PromptGenerator(templates_dir=templates_dir)

    # Read data.
    with open(input_json, "r", encoding="utf-8") as f:
        scenarios = json.load(f)

    results = []

    for item in tqdm(scenarios, desc="🧠 Running LLM second-pass alignment check"):
        data = {
            "scenario_dialog": item["scenario_dialog"],
            "top_matches": item["top_matches"]
        }

        # Build prompt.
        prompt = prompt_gen.generate_prompt(prompt_task, data)
        parsed = prompt
        try:
            # Call model.
            response_text = adaptor.generate_response(model_name, prompt)

            # Try to parse as JSON.
            try:
                parsed = safe_parse_json(response_text.strip())
                llm_output = {
                    "parsed": True,
                    "content": parsed
                }
            except json.JSONDecodeError:
                print(f"[⚠️ JSON Decode Error] scene {item['scene']} scenario {item['scenario']}")
                llm_output = {
                    "parsed": False,
                    "raw_text": response_text.strip()
                }

            # Save result.
            results.append({
                "scene": item["scene"],
                "scenario": item["scenario"],
                'characters': item["characters"],
                "description": item.get("description", ""),
                "scenario_dialog": item["scenario_dialog"],
                "llm_check": llm_output
            })

        except Exception as e:
            print(f"[❌ ERROR] scene {item['scene']} scenario {item['scenario']} -> {e}")
            continue

    # Save results.
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nSecond-pass alignment check complete. Results saved to: {output_json}")

    return results

def batch_llm_alignment_check(
        input_dir: str,
        output_dir: str,
        api_config: dict,
        model_name: str,
        prompt_task: str = "check_compare",
        templates_dir: str = "../prompt_temples",
        temperature: float = 0.0
):
    episode_list = [
        '101', '102', '103', '104', '105', '106', '107', '110', '111', '112',
        '113', '114', '115', '116', '119', '120', '121', '123', '124'
    ]
    for episode in episode_list:
        input_json = os.path.join(input_dir, f"{episode}_matched.json")
        output_json = os.path.join(output_dir, f"{episode}_match_llm_checked.json")
        run_llm_alignment_check(
            input_json=input_json,
            output_json=output_json,
            api_config=api_config,
            model_name=model_name,
            prompt_task=prompt_task,
            templates_dir=templates_dir,
            temperature=temperature
        )
