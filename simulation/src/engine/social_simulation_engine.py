from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List
import random

from src.core.simulation_state import SimulationState
from src.core.types import DialogueTurn, AgentOutput, VisionDescriptionResult
from src.agents.agent_builder import (
    build_system_prompt,
    build_user_prompt,
    build_image_edit_prompt,
    build_group_image_describe_prompt,
    build_collage_describe_prompt,
)
from src.agents.agent_runer import run_agent
from src.agents.vision_describer import describe_group_image, describe_collage_for_speaker
from src.multimodal.image_composer import ImageComposer
from src.core.memory import MemoryLogger
from src.configs.configs import (
    MULTI_MODELS,
    IMAGE_EDIT_PROMPT_PATH,
    IMAGE_GROUP_DESCRIBE_PROMPT_PATH,
    IMAGE_COLLAGE_DESCRIBE_PROMPT_PATH,
)
from src.utils.file_utils import ensure_dir


@dataclass
class SocialSimulationEngine:
    llms: Dict
    composer: ImageComposer
    editor: Any
    system_prompt_path: Path
    user_prompt_path: Path
    memory: MemoryLogger

    def choose_speaker(self, state, round_idx: int, window: int = 3):
        chars = state.characters
        hist = state.speaker_history
        assert chars, "state.characters is empty"

        suggested = state.current_speaker if state.current_speaker in chars else None

        last_pos = {c: -1 for c in chars}
        for i in range(len(hist) - 1, -1, -1):
            s = hist[i]
            if s in last_pos and last_pos[s] == -1:
                last_pos[s] = i

        gap = {
            c: (len(hist) - last_pos[c]) if last_pos[c] != -1 else float("inf")
            for c in chars
        }

        recent = set(hist[-window:]) if window > 0 else set()
        missing = [c for c in chars if c not in recent]
        if missing:
            max_gap = max(gap[c] for c in missing)
            candidates = [c for c in missing if gap[c] == max_gap]
            return random.choice(candidates)

        if suggested is not None:
            return suggested
        return chars[(round_idx - 1) % len(chars)]

    @staticmethod
    def _uses_visual_pipeline(mode: str) -> bool:
        return mode in ("multimode", "text_with_emotion")

    @staticmethod
    def _uses_raw_images(mode: str) -> bool:
        return mode == "multimode"

    @staticmethod
    def _uses_visual_text(mode: str) -> bool:
        return mode == "text_with_emotion"

    def _build_collage(self, state: SimulationState, round_idx: int, speaker: str) -> str:
        if self.composer is None:
            raise RuntimeError(f"mode requires composer but composer is None")
        return self.composer.make_others_collage(
            ordered_characters=state.characters,
            images_map=state.curr_individual_images,
            title=f"Round {round_idx-1}",
            out_name_prefix=f"{state.sim_id}_r{round_idx}_{speaker}",
            save=True,
            return_image=False,
        )

    def _describe_group_image_once(self, state: SimulationState, llm) -> VisionDescriptionResult | None:
        if state.group_image_description is not None:
            return None

        system_prompt = (
            "You are a careful visual scene describer. "
            "Return valid JSON only. Avoid hidden reasoning and unsupported claims."
        )
        user_prompt = build_group_image_describe_prompt(
            template_path=IMAGE_GROUP_DESCRIBE_PROMPT_PATH,
            description=state.description,
            characters=state.characters,
        )
        result = describe_group_image(
            llm=llm,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_path=state.group_image,
        )
        state.group_image_description = result.parsed
        state.group_image_description_trace = {
            "raw": result.raw,
            "system_prompt": result.system_prompt,
            "user_prompt": result.user_prompt,
            "image_paths": result.image_paths,
        }
        return result

    def _describe_collage_for_speaker(
        self,
        state: SimulationState,
        llm,
        speaker: str,
        round_idx: int,
        collage_path: str,
    ) -> VisionDescriptionResult:
        system_prompt = (
            "You are a careful visual state describer for social simulation. "
            "Return valid JSON only. Keep observations grounded in the provided collage."
        )
        user_prompt = build_collage_describe_prompt(
            template_path=IMAGE_COLLAGE_DESCRIBE_PROMPT_PATH,
            speaker=speaker,
            round_idx=round_idx,
            characters=state.characters,
        )
        result = describe_collage_for_speaker(
            llm=llm,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_path=collage_path,
        )
        state.prev_round_visual_text_by_speaker[speaker] = result.parsed
        state.visual_text_history.append(
            {
                "turn": round_idx,
                "speaker": speaker,
                "collage_path": collage_path,
                "group_image_description": state.group_image_description,
                "collage_description": result.parsed,
            }
        )
        return result

    def step(self, state: SimulationState, mode: str, round_idx: int, edited_individual_dir: Any) -> Dict[str, Any]:
        speaker = self.choose_speaker(state, round_idx, window=4)
        state.speaker_history.append(speaker)

        llm = self.llms[speaker]

        collage_path: str | None = None
        group_desc_result: VisionDescriptionResult | None = None
        collage_desc_result: VisionDescriptionResult | None = None

        if self._uses_visual_pipeline(mode):
            if self.composer is None:
                raise RuntimeError(f"mode={mode} requires composer but composer is None")
            if self.editor is None:
                raise RuntimeError(f"mode={mode} requires editor but editor is None")
            collage_path = self._build_collage(state, round_idx, speaker)

        if self._uses_visual_text(mode):
            group_desc_result = self._describe_group_image_once(state, llm)
            print(state.group_image_description)
            collage_desc_result = self._describe_collage_for_speaker(
                state=state,
                llm=llm,
                speaker=speaker,
                round_idx=round_idx,
                collage_path=collage_path,
            )

        system_prompt = build_system_prompt(
            template_path=self.system_prompt_path,
            speaker=speaker,
            goals=state.goals,
            individual_informations=state.individual_informations,
            characters=state.characters,
        )
        dialogue_history_dicts = [{"speaker": t.speaker, "message": t.message} for t in state.dialogue_history]
        user_prompt = build_user_prompt(
            template_path=self.user_prompt_path,
            background=state.background,
            description=state.description,
            dialogue_history=dialogue_history_dicts,
            speaker=speaker,
            round_idx=round_idx,
            characters=state.characters,
            prev_emotions=state.prev_emotions,
            prev_emotion_descriptions=state.prev_emotion_descriptions,
            prev_facial_expressions=state.prev_facial_expressions,
            prev_body_actions=state.prev_body_actions,
            group_image_description=state.group_image_description if self._uses_visual_text(mode) else None,
            collage_description=collage_desc_result.parsed if collage_desc_result else None,
        )

        images: List[str] = []
        if self._uses_raw_images(mode):
            images = [state.group_image, collage_path]

        agent_out: AgentOutput = run_agent(
            llm=llm,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            images=images,
            mode=mode,
        )
        print(agent_out)
        state.dialogue_history.append(DialogueTurn(speaker=speaker, message=agent_out.message))

        if self._uses_visual_pipeline(mode):
            state.snapshot_prev_images()
            if bool(agent_out.image_edit):
                edit_prompt = build_image_edit_prompt(
                    template_path=IMAGE_EDIT_PROMPT_PATH,
                    facial_expression=agent_out.facial_expression,
                    body_actions=agent_out.body_actions,
                    emotion=agent_out.emotion,
                    emotion_description=agent_out.emotion_description,
                )
                new_path = self.editor.edit(
                    image_path=state.individual_images.get(speaker, state.prev_individual_images[speaker]),
                    edit_prompt=edit_prompt,
                    character=speaker,
                    round_idx=round_idx,
                    EDITED_INDIVIDUAL_DIR=edited_individual_dir,
                )
                state.curr_individual_images[speaker] = str(new_path)

        if agent_out.emotion:
            state.prev_emotions[speaker] = agent_out.emotion
        if getattr(agent_out, "emotion_description", None):
            state.prev_emotion_descriptions[speaker] = agent_out.emotion_description
        if agent_out.facial_expression:
            state.prev_facial_expressions[speaker] = agent_out.facial_expression
        if agent_out.body_actions:
            state.prev_body_actions[speaker] = agent_out.body_actions

        ns = agent_out.next_speaker
        if isinstance(ns, str) and ns in state.characters:
            state.current_speaker = ns
        else:
            idx = state.characters.index(speaker)
            state.current_speaker = state.characters[(idx + 1) % len(state.characters)]

        record = {
            "turn": round_idx,
            "mode": mode,
            "speaker": speaker,
            "dialog_history": [turn.to_dict() for turn in state.dialogue_history],
            "images": [str(p) for p in images],
            "visual_inputs": {
                "group_image_path": state.group_image if self._uses_visual_text(mode) else "",
                "collage_path": collage_path or "",
            },
            "visual_text_context": {
                "group_image_description": state.group_image_description if self._uses_visual_text(mode) else {},
                "collage_description": collage_desc_result.parsed if collage_desc_result else {},
                "group_image_raw_output": state.group_image_description_trace.get("raw", "") if self._uses_visual_text(mode) else "",
                "collage_raw_output": collage_desc_result.raw if collage_desc_result else "",
                "group_image_prompt": {
                    "system_prompt": state.group_image_description_trace.get("system_prompt", "") if self._uses_visual_text(mode) else "",
                    "user_prompt": state.group_image_description_trace.get("user_prompt", "") if self._uses_visual_text(mode) else "",
                },
                "collage_prompt": {
                    "system_prompt": collage_desc_result.system_prompt if collage_desc_result else "",
                    "user_prompt": collage_desc_result.user_prompt if collage_desc_result else "",
                },
            },
            "agent_output": {
                "message": agent_out.message,
                "inner_thought": agent_out.inner_thought,
                "next_speaker": agent_out.next_speaker,
                "emotion": agent_out.emotion,
                "emotion_description": getattr(agent_out, "emotion_description", ""),
                "image_edit": bool(getattr(agent_out, "image_edit", False)),
                "facial_expression": agent_out.facial_expression,
                "body_actions": agent_out.body_actions,
            },
            "state_after": {
                "current_speaker": state.current_speaker,
                "individual_images": {
                    k: str(v) for k, v in (
                        state.curr_individual_images.items()
                        if self._uses_visual_pipeline(mode) else state.individual_images.items()
                    )
                },
                "dialogue_len": len(state.dialogue_history),
            }
        }

        return record

    def run(self, state: SimulationState, mode: str, max_rounds: int, key: int, local_model: str, IMAGES_DIR: Any) -> List[Dict[str, Any]]:
        all_records: List[Dict[str, Any]] = []
        if IMAGES_DIR is not None:
            if key == -1:
                edited_individual_dir = IMAGES_DIR / f"{local_model}_{local_model}" / f"{state.sim_id}_{local_model}_{local_model}" / "edited_individual"
            else:
                edited_individual_dir = IMAGES_DIR / f"{MULTI_MODELS[0]}_{MULTI_MODELS[1]}" / f"{state.sim_id}_{MULTI_MODELS[0]}_{MULTI_MODELS[1]}" / "edited_individual"
            ensure_dir(edited_individual_dir)
        else: edited_individual_dir = None
        for r in range(1, max_rounds + 1):
            rec = self.step(state, mode=mode, round_idx=r, edited_individual_dir=edited_individual_dir)
            all_records.append(rec)
        return all_records
