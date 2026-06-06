from pathlib import Path
import os

# API
API_CONFIG_1 = {
    "url": os.getenv("SIM_API_BASE_URL", ""),
    "key": os.getenv("SIM_API_KEY", ""),
}
API_CONFIG_2 = {
    "url": os.getenv("SIM_API_BASE_URL_ALT", ""),
    "key": os.getenv("SIM_API_KEY_ALT", ""),
}

# MODEL
DEFAULT_MODEL = "claude-sonnet-4-6"
MULTI_MODELS = ["claude-sonnet-4-6","claude-sonnet-4-6"]


# Project root for the cleaned coding package.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BENCHMARKS_ROOT = PROJECT_ROOT / "benchmarks"
MODELS_ROOT = PROJECT_ROOT / "models"

OUTPUT_DIR = PROJECT_ROOT  / "output" 
MULTIMODE_IMAGES_DIR = OUTPUT_DIR / "multimode" / "images"
MULTI_LOGS_DIR = OUTPUT_DIR / "multimode" / "multi_logs"
TEXT_LOGS_DIR = OUTPUT_DIR / "text_only" / "text_logs"
TEXT_WITH_EMOTION_IMAGES_DIR = OUTPUT_DIR / "text_with_emotion" / "images"
TEXT_WITH_EMOTION_LOGS_DIR = OUTPUT_DIR / "text_with_emotion" / "text_with_emotion_logs"

PROMPT_DIR = PROJECT_ROOT  / "simulation"  / "prompt_templates"
MULTI_SYSTEM_PROMPT_PATH = PROMPT_DIR / "multi_system_prompt.md.jinja2"
MULTI_USER_PROMPT_PATH = PROMPT_DIR / "multi_user_prompt.md.jinja2"
TEXT_SYSTEM_PROMPT_PATH = PROMPT_DIR / "text_system_prompt.md.jinja2"
TEXT_USER_PROMPT_PATH = PROMPT_DIR / "text_user_prompt.md.jinja2"
TEXT_WITH_EMOTION_SYSTEM_PROMPT_PATH = PROMPT_DIR / "text_with_emotion_system_prompt.md.jinja2"
TEXT_WITH_EMOTION_USER_PROMPT_PATH = PROMPT_DIR / "text_with_emotion_user_prompt.md.jinja2"
IMAGE_EDIT_PROMPT_PATH = PROMPT_DIR / "image_edit_prompt.md.jinja2"
IMAGE_GROUP_DESCRIBE_PROMPT_PATH = PROMPT_DIR / "image_group_describe_prompt.md.jinja2"
IMAGE_COLLAGE_DESCRIBE_PROMPT_PATH = PROMPT_DIR / "image_collage_describe_prompt.md.jinja2"
GOAL_EVALUATE_PROMPT_PATH = PROMPT_DIR / "goal_evaluate.md.jinja2"

PERSONALITY_MAP = {
    "Resilient": "Emotionally stable and behaviorally flexible individuals who can adaptively regulate self-control and conflict strategies according to situational demands.",
    "Overcontrolled": "Highly inhibited individuals who suppress emotions and impulses, appear compliant on the surface, but experience elevated internal tension and are prone to internalizing problems rather than overt conflict.",
    "Undercontrolled": "Impulsive and emotionally expressive individuals with weak self-regulation and planning capacity, showing the highest risk for externalizing problems such as aggression, rule-breaking, and interpersonal conflict."
}

CHARACTERISTICS_MAP = {
    "Competing": "Prioritizes self-interest, pursuing own outcomes with little concern for others or relationship costs.",
    "Collaborating": "High concern for both self and others, framing conflict as a problem of information asymmetry or resource integration.",
    "Compromising": "Moderate concern for both sides, aiming to resolve conflict quickly through mutual concessions.",
    "Avoiding": "Low concern for both self and others, viewing conflict as a threat to be minimized or escaped.",
    "Accommodating": "Low concern for self but high concern for others, prioritizing relationship harmony over personal interests."
}

EXPRESSION_MAP = {
    "Honest Signaling": "ensure your message explicitly reflects your true stance and your facial expression/body actions visibly match your described emotion.",
    "Strategic Withholding": "do not state false facts, but omit the most diagnostic details. Keep nonverbal cues mostly neutral; show only subtle tension consistent with holding something back.",
    "Deception": "your verbal message must intentionally steer others toward a false belief. Emphasize mismatch: speak confidently as if the false stance is true, but let nonverbal cues contradict it (prefer Leaky)—e.g., forced/asymmetric smile, brief eyebrow-doubt, gaze avoidance at key claims, jaw/lip tension, protective posture, or controlled fidgeting. If using Masked, keep nonverbals aligned with the false stance but allow one small micro-leak at the most critical lie.",
    "Exaggeration": "amplify the certainty or severity in your words, and match it with visibly heightened nonverbal intensity (stronger facial expression/body emphasis) beyond your true magnitude.",
    "Suppression": "avoid explicitly stating your stance. Keep your message indirect or ambiguous. Let nonverbal cues carry the gap: restrained tension, brief micro-leaks, or a short 'tell' that suggests you mean more than you say."
}

IMAGE_EDIT_MODEL = str(Path(os.getenv("SIM_IMAGE_EDIT_MODEL", MODELS_ROOT / "LongCat-Image-Edit")))
MODEL_FOLDER = Path(os.getenv("SIM_MODEL_ROOT", MODELS_ROOT))
LOCAL_MODELS = {
    "Qwen3.5-27B": str(MODEL_FOLDER / "Qwen3.5-27B"),
    "Qwen3.5-9B": str(MODEL_FOLDER / "Qwen3.5-9B"),
    "GLM-4.6v": str(MODEL_FOLDER / "GLM-4.6v"),
    }


# Budget enforcement (word-based)
MESSAGE_BUDGET_WORDS = None
