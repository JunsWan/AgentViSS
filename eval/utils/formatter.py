from typing import Dict, List

class Formatter:

    @staticmethod
    def _format_goals_by_types(
        goals: Dict[str, Dict[str, str]],
        allowed_types: List[str]
    ) -> str:

        lines = []

        for character, goal_dict in goals.items():
            lines.append(f'"{character}":')

            goal_index = 1

            for goal_type, goal_text in goal_dict.items():
                if goal_type not in allowed_types:
                    continue

                lines.append(
                    f'  - Goal {goal_index} ({goal_type}): "{goal_text}"'
                )
                goal_index += 1

        return "\n".join(lines)

    @staticmethod
    def format_goals_block(
        goals: Dict[str, Dict[str, str]]
    ) -> str:
        return Formatter._format_goals_by_types(
            goals,
            allowed_types=[
                "expression_task",
                "characteristic_task",
                "interaction_regulation_task",
                "interaction_outcome_task",
            ]
        )

    @staticmethod
    def format_outcome_goal_block(
        goals: Dict[str, Dict[str, str]]
    ) -> str:
        return Formatter._format_goals_by_types(
            goals,
            allowed_types=[
                "interaction_outcome_task"
            ]
        )

    @staticmethod
    def format_selected_goals_block(
        goals: Dict[str, Dict[str, str]],
        allowed_types: List[str]
    ) -> str:
        return Formatter._format_goals_by_types(
            goals,
            allowed_types=allowed_types
        )

    @staticmethod
    def format_expression_characteristic_block(
        goals: Dict[str, Dict[str, str]]
    ) -> str:
        return Formatter.format_selected_goals_block(
            goals,
            allowed_types=[
                "expression_task",
                "characteristic_task",
            ]
        )

    @staticmethod
    def format_regulation_outcome_block(
        goals: Dict[str, Dict[str, str]]
    ) -> str:
        return Formatter.format_selected_goals_block(
            goals,
            allowed_types=[
                "interaction_regulation_task",
                "interaction_outcome_task",
            ]
        )

    @staticmethod
    def build_scene_evidence_with_thought_and_emotion(
        role_play_evidence: List[dict]
    ) -> str:

        lines = []

        for turn in role_play_evidence:
            turn_id = turn.get("turn", "?")
            speaker = turn.get("speaker", "Unknown")
            speak = turn.get("speak", "").strip()
            inner = turn.get("inner_thought", "").strip()
            emotion = turn.get("emotion_description", "").strip()

            block = f'Turn {turn_id} — {speaker}: "{speak}"'

            if inner:
                block += f'\n  [Inner Thought]: {inner}'

            if emotion:
                block += f'\n  [Emotion Description]: {emotion}'

            lines.append(block)

        return "\n".join(lines)

    @staticmethod
    def format_character_block(characters: List[str]) -> str:
        lines = []
        for c in characters:
            lines.append(f'- "{c}"')
        return "\n".join(lines)
