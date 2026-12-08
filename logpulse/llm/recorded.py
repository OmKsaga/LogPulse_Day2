"""Prompt-keyed replay adapted from RecoverIT's reasoning/provider/recorded_provider.py."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from logpulse.config import GEMINI_MODEL
from logpulse.llm.gemini import LLMResponse


def prompt_hash(system: str | None, prompt: str, model: str) -> str:
    key = json.dumps([system or "", prompt, model.removeprefix("models/")])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class RecordedLLMClient:
    def __init__(self, cache_dir: Path, model: str = GEMINI_MODEL) -> None:
        self.cache_dir = Path(cache_dir)
        self.model = model

    def complete(
        self, prompt: str, system_instruction: str | None = None,
        json_mode: bool = False, temperature: float = 0.0,
    ) -> LLMResponse:
        key = prompt_hash(system_instruction, prompt, self.model)
        try:
            record = json.loads((self.cache_dir / f"{key}.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise KeyError(key) from None
        result = LLMResponse(**record)
        if not isinstance(result.content, str) or not result.content.strip():
            raise ValueError("Recorded response has no text")
        return result
