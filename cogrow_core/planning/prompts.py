"""Read user-editable planner prompts from the repository assets."""
from pathlib import Path

PROMPTS = Path(__file__).resolve().parents[2] / "assets" / "prompts"


def read_prompt(relative_path: str) -> str:
    return (PROMPTS / relative_path).read_text(encoding="utf-8")
