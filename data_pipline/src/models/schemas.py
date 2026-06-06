from typing import Dict, Any, List

EMOTION_ENUM = ["Joy", "Sadness", "Fear", "Anger", "Surprise", "Disgust", "Neutral"]

def build_goal_emotion_schema(characters: List[str]) -> Dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "social_goals_with_initial_emotion",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    char: {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "goal": {
                                "type": "array",
                                "items": {"type": "string"},
                                "minItems": 1
                            },
                            "initial_emotion": {"type": "string", "enum": EMOTION_ENUM},
                            "description": {"type": "string"}
                        },
                        "required": ["goal", "initial_emotion", "description"]
                    }
                    for char in characters
                },
                "required": characters
            }
        }
    }


def build_goal_review_schema(characters: List[str]) -> Dict[str, Any]:
    """
    Output for each character:
    - revised_goal: list[str]  (new goals to persist)
    - split_applied: bool      (whether a split was applied)
    - objectivity_fixed: bool  (whether non-objective or unmeasurable wording was rewritten)
    - issues: list[str]        (issue labels/descriptions found during review)
    - rationale: string        (brief audit rationale)
    """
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
