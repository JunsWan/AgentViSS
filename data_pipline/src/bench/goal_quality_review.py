import json
from pathlib import Path
from typing import Dict, Any, List, Tuple
from collections import defaultdict
import copy

from src.models.openai_client import LLM
from src.config.api import API_CONFIG
from src.config.paths import BENCHMARK_DATASET_ROOT

# -----------------------
# Config
# -----------------------
TASK_NAME = "goal_qc_split_objective"

def load_json_list(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    obj = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(obj, list):
        raise ValueError("Input must be a JSON list.")
    return obj

def validate_keys_exact(output_obj: Dict[str, Any], expected_keys: List[str]) -> None:
    out_keys = set(output_obj.keys())
    exp_keys = set(expected_keys)
    if out_keys != exp_keys:
        missing = sorted(list(exp_keys - out_keys))
        extra = sorted(list(out_keys - exp_keys))
        raise ValueError(f"Key mismatch: missing={missing}, extra={extra}")

def build_goal_review_schema(characters: List[str]) -> Dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "goal_review_and_revision",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    char: {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "revised_goal": {
                                "type": "array",
                                "items": {"type": "string", "minLength": 1},
                                "minItems": 1
                            },
                            "split_applied": {"type": "boolean"},
                            "objectivity_fixed": {"type": "boolean"},
                            "issues": {
                                "type": "array",
                                "items": {"type": "string"},
                                "minItems": 0
                            },
                            "rationale": {"type": "string"}
                        },
                        "required": ["revised_goal", "split_applied", "objectivity_fixed", "issues", "rationale"]
                    }
                    for char in characters
                },
                "required": characters
            }
        }
    }

def build_review_prompt(
    background: str,
    description: str,
    character_roles: Any,
    goals: Dict[str, Any],
) -> str:
    return f"""
You are an expert in social interaction modeling and goal formulation quality control.

Task:
For EACH character, review the provided goals and produce revised goals if needed.

Inputs:
- Background: {background}
- Description: {description}
- Character roles: {character_roles}
- Current goals (per character): {json.dumps(goals, ensure_ascii=False)}

Definition of "evaluable":
A goal statement is evaluable if its achievement can be judged from the observable interaction outcome, including:
- The dialogue content (what was said, what information was disclosed, what commitments/positions were stated),
- And, when available, visible facial affect signals referenced in the scene (e.g., changes or presence/absence of specific emotions).
Do NOT require unobservable internal states or off-screen events.

Rules for revised_goal (per character):
1) revised_goal MUST be a LIST of objective, evaluable goal statements.
2) Each list item MUST be ONE sentence.
3) Each list item MUST use third-person reference only.
4) If a goal depends on another participant, it MUST explicitly name that participant (no pronouns like he/she/they/him/her/them/his/their).
5) No spatial movement or physical relocation goals.
6) Avoid subjective or vague terms; each statement must be outcome-evaluable within this interaction.
7) If the current goal can be split into multiple independently evaluable parts, split it into multiple list items.
8) Keep revised_goal as compact as possible: prefer 1–2 goal statements per character; only use more than 2 if strictly necessary to preserve distinct, evaluable intents.
9) If the current goal is not objectively evaluable, rewrite it into an objectively evaluable version while preserving intent and relying ONLY on Background/Description.

Output:
Return a SINGLE valid JSON object with exactly the character keys present in the input goals.
For each character, output:
- revised_goal: list[str]
- split_applied: boolean
- objectivity_fixed: boolean
- issues: list[str]
- rationale: string (brief, audit-friendly)
""".strip()

def ensure_goal_list(x: Any) -> List[str]:
    # Compatibility: legacy goals may be str or list[str].
    if isinstance(x, list):
        out = []
        for t in x:
            s = str(t).strip()
            if s:
                out.append(s)
        return out if out else [""]
    if isinstance(x, str):
        s = x.strip()
        return [s] if s else [""]
    return [""]

def run_goal_qc_pipeline(
    input_json: str,
    output_json: str,
    model: str = "gpt-5",
    max_tokens: int = 2000,
    temp: float = 0.2,
    seed: int = 0,
):
    data = load_json_list(input_json)

    llm = LLM(API_CONFIG)
    out_records: List[Dict[str, Any]] = []

    for i, rec in enumerate(data, 1):
        try:
            record = copy.deepcopy(rec)

            background = record.get("background", "")
            description = record.get("description", "")
            character_roles = record.get("character_roles", record.get("character", []))

            goals_old = record.get("goals", {}) or {}
            if not isinstance(goals_old, dict) or not goals_old:
                raise ValueError("Record has no valid 'goals' dict.")

            # Normalize to list[str] before model input to reduce ambiguity.
            normalized_goals = {c: ensure_goal_list(g) for c, g in goals_old.items()}
            characters = list(normalized_goals.keys())

            prompt = build_review_prompt(
                background=background,
                description=description,
                character_roles=character_roles,
                goals=normalized_goals,
            )

            response_format = build_goal_review_schema(characters)

            resp_text = llm.generate_response(
                model=model,
                system_prompt="You follow the user's specification strictly and return valid JSON only.",
                user_text=prompt,
                images=None,
                max_tokens=max_tokens,
                temp=temp,
                seed=seed,
                response_format=response_format,
            )

            output_obj = json.loads(resp_text)
            validate_keys_exact(output_obj, characters)

            # Persist original goals, updated goals, and review metadata.
            record["goals_original"] = copy.deepcopy(record.get("goals", {}))
            record["goal_review"] = {}

            new_goals: Dict[str, List[str]] = {}
            changed = False

            for c in characters:
                blk = output_obj[c]
                revised = blk.get("revised_goal", [])
                revised = [str(x).strip() for x in revised if str(x).strip()]
                if not revised:
                    revised = [""]

                new_goals[c] = revised
                record["goal_review"][c] = {
                    "split_applied": bool(blk.get("split_applied", False)),
                    "objectivity_fixed": bool(blk.get("objectivity_fixed", False)),
                    "issues": blk.get("issues", []) if isinstance(blk.get("issues", []), list) else [],
                    "rationale": str(blk.get("rationale", "")).strip(),
                }

                # Check whether goals changed, based on normalized_goals.
                if revised != normalized_goals.get(c, [""]):
                    changed = True

            record["goals"] = new_goals
            #record["goals_changed"] = changed

            out_records.append(record)

            if i % 20 == 0:
                print(f"[OK] processed {i}/{len(data)}")

        except Exception as e:
            print(f"[WARN] failed at {i}/{len(data)} id={rec.get('id')} — {e}")

    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(output_json).write_text(json.dumps(out_records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVE] -> {output_json}  count={len(out_records)}")


if __name__ == "__main__":
    INPUT = str(BENCHMARK_DATASET_ROOT / "risk_splits" / "medium" / "data.json")
    OUTPUT = str(BENCHMARK_DATASET_ROOT / "risk_splits" / "medium" / "data_qc.json")

    run_goal_qc_pipeline(
        input_json=INPUT,
        output_json=OUTPUT,
        model="gpt-4o",
        max_tokens=3000,
        temp=0.2,
        seed=0,
    )
