import os


API_CONFIG = {
    "key": os.getenv("OPENAI_API_KEY") or os.getenv("GPT_IMAGE_API_KEY", ""),
    "url": os.getenv("OPENAI_BASE_URL") or os.getenv("GPT_IMAGE_BASE_URL", ""),
}
