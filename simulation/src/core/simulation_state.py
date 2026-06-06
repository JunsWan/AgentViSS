from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from src.core.types import DialogueTurn, SimulationInput

@dataclass
class SimulationState:
    sim_id: str
    characters: List[str] 
    goals: Dict[str, Any]
    individual_informations: Dict[str, Dict[str, Any]]
    background: str
    description: str

    group_image: str
    individual_images: Dict[str, str]

    dialogue_history: List[DialogueTurn] = field(default_factory=list)
    current_speaker: Optional[str] = None

    curr_individual_images: Dict[str, str] = field(default_factory=dict)
    prev_individual_images: Dict[str, str] = field(default_factory=dict)
    prev_emotions: Dict[str, str] = field(default_factory=dict)
    prev_emotion_descriptions: Dict[str, str] = field(default_factory=dict)
    prev_facial_expressions: Dict[str, str] = field(default_factory=dict)
    prev_body_actions: Dict[str, str] = field(default_factory=dict)
    speaker_history: List = field(default_factory=list)
    group_image_description: Optional[Dict[str, Any]] = None
    group_image_description_trace: Dict[str, Any] = field(default_factory=dict)
    prev_round_visual_text_by_speaker: Dict[str, Any] = field(default_factory=dict)
    visual_text_history: List[Dict[str, Any]] = field(default_factory=list)


    @staticmethod
    def from_input(inp: SimulationInput) -> "SimulationState":
        prev_facial_expressions = {}
        prev_body_actions = {}
        for character in inp.character:
            prev_facial_expressions[character] = None
            prev_body_actions[character] = None

        return SimulationState(
            sim_id=inp.id,
            characters=inp.character,
            goals=inp.goals,
            individual_informations=inp.individual_informations,
            background=inp.background,
            description=inp.description,
            group_image=inp.group_image,
            individual_images=inp.individual_images.copy(),
            curr_individual_images=inp.individual_images.copy(),
            prev_individual_images=inp.individual_images.copy(),
            prev_emotions=inp.emotions,
            prev_emotion_descriptions=inp.emotion_descriptions,
            prev_facial_expressions = prev_facial_expressions,
            prev_body_actions = prev_body_actions,
            speaker_history = [],
            group_image_description=None,
            group_image_description_trace={},
            prev_round_visual_text_by_speaker={},
            visual_text_history=[],
        )

    def snapshot_prev_images(self) -> None:
        self.prev_individual_images = self.curr_individual_images.copy()

    def last_message_of(self, name: str) -> str:
        for t in reversed(self.dialogue_history):
            if t.speaker == name:
                return t.message
        return ""
