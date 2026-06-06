from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Any, Optional
from pathlib import Path

@dataclass
class SimulationInput:
    id: str
    character: List[str]  
    goals: Dict[str, Any]
    individual_informations: Dict[str, Dict[str, Any]]
    background: str
    description: str
    group_image: str
    individual_images: Dict[str, str]
    emotions: Dict[str, str]
    emotion_descriptions: Dict[str, str]
    meta: Dict

@dataclass
class DialogueTurn:
    speaker: str
    message: str
    
    def to_dict(self):
        return {
            "speaker": self.speaker,
            "message": self.message,
        }

@dataclass
class AgentOutput:
    message: str
    inner_thought: str
    next_speaker: str

    # Optional fields; text_only mode uses defaults.
    emotion: str = ""
    emotion_description: str = ""
    image_edit: bool = False
    facial_expression: str = ""
    body_actions: str = ""


@dataclass
class GroupImageDescription:
    scene_summary: str
    scene_character_summary: str


@dataclass
class CollageDescription:
    other_character_observations: List[Dict[str, Any]]


@dataclass
class VisionDescriptionResult:
    parsed: Dict[str, Any]
    raw: str
    system_prompt: str
    user_prompt: str
    image_paths: List[str]
