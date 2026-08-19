import os
import yaml
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


def _load_prompt(name: str) -> dict:
    with open(PROMPTS_DIR / f"{name}.yaml") as f:
        return yaml.safe_load(f)


class Config:
    # LLM
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL:   str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

    # AWS Bedrock (optional fallback)
    AWS_ACCESS_KEY_ID:     str = os.getenv("AWS_BEDROCK_ACCESS_KEY_ID", "")
    AWS_SECRET_ACCESS_KEY: str = os.getenv("AWS_BEDROCK_SECRET_ACCESS_KEY", "")
    AWS_REGION:            str = os.getenv("AWS_BEDROCK_REGION", "us-east-1")
    BEDROCK_MODEL_ID:      str = os.getenv("AWS_BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0")

    # Icon generation
    ICON_BASE_MODEL:  str = os.getenv("ICON_BASE_MODEL", "runwayml/stable-diffusion-v1-5")
    ICON_LORA_REPO:   str = os.getenv("ICON_LORA_REPO", "")   # HF Hub repo for ETH LoRA weights
    ICON_LORA_TRIGGER: str = os.getenv("ICON_LORA_TRIGGER", "sks")

    # Storage
    OUTPUT_DIR: Path = Path(os.getenv("OUTPUT_DIR", "/tmp/easyread"))

    # Prompts (loaded from YAML once at import time)
    simplify_text: dict = _load_prompt("simplify_text")
    validate_text: dict = _load_prompt("validate_text")
    revise_text:   dict = _load_prompt("revise_text")
