from __future__ import annotations
from pathlib import Path
from pydoc import describe
from typing import Dict, Any, List
from jinja2 import Template

from src.configs.configs import PERSONALITY_MAP, CHARACTERISTICS_MAP, MESSAGE_BUDGET_WORDS, EXPRESSION_MAP

def render_template(path: Path, context: Dict[str, Any]) -> str:
    tmpl = Template(path.read_text(encoding="utf-8"))
    return tmpl.render(**context)

def build_system_prompt(
    template_path: Path,
    speaker: str,
    goals: Dict[str, str],
    individual_informations: Dict[str, Dict[str, Any]],
    characters: List[str],
) -> str:
    information = individual_informations.get(speaker, {})
    ctx = {
        "name": speaker,
        "goal": goals.get(speaker, ""),
        "gender": information.get("gender", ""),
        "age": information.get("age", ""),
        "occupation": information.get("occupation", ""),
        "personality": PERSONALITY_MAP[information.get("personality","")],
        "characteristics": CHARACTERISTICS_MAP[information.get("characteristics","")],
        "expression_style": EXPRESSION_MAP[information.get("expression style","")],
        "characters": characters,
        "other_characters": [c for c in characters if c != speaker],
        "message_budget_words": MESSAGE_BUDGET_WORDS
    }
    return render_template(template_path, ctx)

def build_user_prompt(
    template_path: Path,
    background: str,
    description: str,
    dialogue_history: List[Dict[str, str]],
    speaker: str,
    round_idx: int,
    characters: List[str],
    prev_emotions: Dict[str,str],
    prev_emotion_descriptions:Dict[str,str],
    prev_facial_expressions:Dict[str,str],
    prev_body_actions:Dict[str,str],
    group_image_description: Dict[str, Any] | None = None,
    collage_description: Dict[str, Any] | None = None,
) -> str:
    # Dialogue history text
    dialogue_lines = []
    for d in dialogue_history:
        dialogue_lines.append(f"{d['speaker']}: {d['message']}")
    dialogue_text = "\n".join(dialogue_lines) if dialogue_lines else "(No previous dialogue)"

    prev_emotion = prev_emotions[speaker]
    prev_emotion_description = prev_emotion_descriptions[speaker]

    character_observation_lines = []

    if collage_description is not None:
        for item in collage_description.get("other_character_observations", []):
            character_observation_lines.append(
                f"- {item.get('character', '')}: {item.get('visual_description', '')}"
            )

    if group_image_description is not None:
        group_scene_summary = group_image_description.get("scene_summary", "")
        group_scene_character_summary = group_image_description.get("scene_character_summary", "")

    else:
        group_scene_summary = ''
        group_scene_character_summary = ''

    ctx = {
        "round_idx": round_idx,
        "speaker": speaker,
        "background": background,
        "description": description,
        "dialogue_history": dialogue_text,
        "characters_order": characters,
        "prev_emotion": prev_emotion,
        "prev_emotion_description": prev_emotion_description,
        "prev_facial_expression": prev_facial_expressions[speaker],
        "prev_body_action": prev_body_actions[speaker],
        "group_scene_summary": group_scene_summary,
        "group_scene_character_summary": group_scene_character_summary,
        "other_character_observations": "\n".join(character_observation_lines) if character_observation_lines else "(No other-character observations captured)",
    }
    return render_template(template_path, ctx)


def build_group_image_describe_prompt(
    template_path: Path,
    description: str,
    characters: List[str],
) -> str:
    ctx = {
        "description": description,
        "characters": characters,
    }
    return render_template(template_path, ctx)


def build_collage_describe_prompt(
    template_path: Path,
    speaker: str,
    round_idx: int,
    characters: List[str],
) -> str:
    ctx = {
        "speaker": speaker,
        "round_idx": round_idx,
        "characters": characters,
    }
    return render_template(template_path, ctx)

def build_image_edit_prompt(
    template_path: Path,
    facial_expression: str,
    body_actions: str,
    emotion: str,
    emotion_description: str,
):
    ctx = {
        "facial_expression": facial_expression,
        "body_actions": body_actions,
        "emotion": emotion,
        "emotion_description": emotion_description
    }
    return render_template(template_path, ctx)

def build_goal_evaluate_prompt(
    template_path: Path,
    background: str,
    description: str,
    characters: List,
    dialog_history: List,
    goals: Dict,
):
    ctx = {
        "background":background,
        "description":description,
        "characters":characters,
        "dialog_history":dialog_history,
        "goals":goals
    }
    return render_template(template_path, ctx)
