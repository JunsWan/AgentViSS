from typing import Dict, Any, List

MULTI_AGENT_OUTPUT_SCHEMA = {
  "type": "json_schema",
  "json_schema": {
    "name": "dialogue_turn_response",
    "schema": {
      "type": "object",
      "additionalProperties": False,
      "required": [
        "message",
        "inner_thought",
        "emotion",
        "emotion_description",
        "image_edit",
        "facial_expression",
        "body_actions",
        "next_speaker"
      ],
      "properties": {
        "message": {
          "type": "string",
          "description": "The spoken message produced by the character."
        },
        "inner_thought": {
          "type": "string",
          "description": "The character's internal reasoning or thoughts (not spoken aloud)."
        },
        "emotion": {
          "type": "string",
          "enum": [
            "Joy",
            "Sadness",
            "Fear",
            "Anger",
            "Surprise",
            "Disgust",
            "Neutral"
          ],
          "description": "The dominant emotional state of the character."
        },
        "emotion_description": {
          "type": "string",
          "description": "A brief description elaborating the emotional state."
        },
        "image_edit": {
          "type": "boolean",
          "description": "Whether the emotional state has clearly changed compared to the previous turn."
        },
        "facial_expression": {
          "type": "string",
          "description": "Observable facial expression corresponding to the emotion."
        },
        "body_actions": {
          "type": "string",
          "description": "Observable body movements or actions performed by the character."
        },
        "next_speaker": {
          "type": "string",
          "description": "The name of the next speaker, or 'uncertain' if unclear."
        }
      }
    }
  }
}

TEXT_AGENT_OUTPUT_SCHEMA = MULTI_AGENT_OUTPUT_SCHEMA

GROUP_IMAGE_DESCRIPTION_SCHEMA = {
  "type": "json_schema",
  "json_schema": {
    "name": "group_image_description",
    "schema": {
      "type": "object",
      "additionalProperties": False,
      "required": [
        "scene_summary",
        "scene_character_summary"
      ],
      "properties": {
        "scene_summary": {
          "type": "string"
        },
        "scene_character_summary": {
          "type": "string"
        }
      }
    }
  }
}

COLLAGE_DESCRIPTION_SCHEMA = {
  "type": "json_schema",
  "json_schema": {
    "name": "collage_description",
    "schema": {
      "type": "object",
      "additionalProperties": False,
      "required": [
        "other_character_observations"
      ],
      "properties": {
        "other_character_observations": {
          "type": "array",
          "items": {
            "type": "object",
            "additionalProperties": False,
            "required": [
              "character",
              "visual_description"
            ],
            "properties": {
              "character": {"type": "string"},
              "visual_description": {"type": "string"}
            }
          }
        }
      }
    }
  }
}

EVAL_GOAL_COMPLETION_SCHEMA = {
  "type": "json_schema",
  "json_schema": {
    "name": "goal_completion_eval_list",
    "schema": {
      "type": "array",
      "minItems": 1,
      "items": {
        "type": "object",
        "additionalProperties": False,
        "required": [
          "character",
          "goal",
          "status",
          "confidence",
          "concise_evidence"
        ],
        "properties": {
          "character": {
            "type": "string",
            "description": "Character name."
          },
          "goal": {
            "type": "string",
            "description": "The character's stated goal (copied from input). Use empty string if missing."
          },
          "status": {
            "type": "string",
            "enum": ["Achieve", "Partial Achieve", "Not Achieve"],
            "description": "Whether the character achieved the goal, based ONLY on the dialogue evidence."
          },
          "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": "Confidence in the status judgement."
          },
          "concise_evidence": {
            "type": "string",
            "description": "Concise evidence with turn references and short quotes (<= 25 words per quote)."
          }
        }
      }
    }
  }
}
