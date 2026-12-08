"""Sync adapter ported from RecoverIT's reasoning/provider/clients.py and llm_provider.py."""
from __future__ import annotations

import os
from dataclasses import dataclass
from time import sleep
from typing import Protocol

import httpx

from logpulse.config import GEMINI_MODEL


@dataclass(frozen=True)
class LLMResponse:
    content: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMClient(Protocol):
    def complete(
        self, prompt: str, system_instruction: str | None = None,
        json_mode: bool = False, temperature: float = 0.0,
    ) -> LLMResponse: ...


class GeminiClient:
    def __init__(
        self, api_key: str | None = None, model: str = GEMINI_MODEL, timeout: float = 60.0,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        self.model = model.removeprefix("models/")
        self.timeout = timeout

    def complete(
        self, prompt: str, system_instruction: str | None = None,
        json_mode: bool = False, temperature: float = 0.0,
    ) -> LLMResponse:
        if not self.api_key:
            raise ValueError("Gemini requires an API key")

        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        if json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"
        if system_instruction:
            body["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        with httpx.Client(timeout=self.timeout) as client:
            for attempt in range(3):
                response = client.post(url, json=body, headers={"x-goog-api-key": self.api_key})
                if attempt == 2 or not (response.status_code == 429 or response.status_code >= 500):
                    response.raise_for_status()
                    break
                sleep(0.5 * 2 ** attempt)

        data = response.json()
        candidate = next(iter(data.get("candidates", [])), {})
        parts = candidate.get("content", {}).get("parts", [])
        content = "".join(part.get("text", "") for part in parts if not part.get("thought"))
        if not content.strip():
            raise ValueError("Gemini returned no text")
        usage = data.get("usageMetadata", {})
        return LLMResponse(content, usage.get("promptTokenCount", 0),
                           usage.get("candidatesTokenCount", 0))
