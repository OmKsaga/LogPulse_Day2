"""Agent-facing completion helpers adapted from RecoverIT's reasoning/provider/llm_provider.py."""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from pathlib import Path
from typing import Iterator, TypeVar

import httpx
from dotenv import dotenv_values
from pydantic import BaseModel, ValidationError

from logpulse.config import GEMINI_MODEL, LLM_CACHE_DIR, LLM_MODE, ROOT_DIR
from logpulse.llm.gemini import GeminiClient, LLMClient, LLMResponse
from logpulse.llm.recorded import RecordedLLMClient, prompt_hash as prompt_hash
from logpulse.llm.redact import redact_text

Model = TypeVar("Model", bound=BaseModel)
_PROVIDER_ERRORS = (httpx.HTTPError, OSError, ValueError, KeyError, TypeError, AttributeError)

# Which agent is calling the LLM. Set by the graph nodes / CLI with ``llm_agent("skeptic")`` so each
# agent can use its own key (GEMINI_API_KEY_SKEPTIC, ...); falls back to the shared GEMINI_API_KEY.
_CURRENT_AGENT: ContextVar[str | None] = ContextVar("logpulse_llm_agent", default=None)
LLM_AGENTS = ("sentinel", "skeptic", "oracle", "advisor")


@contextmanager
def llm_agent(name: str | None) -> Iterator[None]:
    """Attribute LLM calls inside this block to ``name`` (selects ``GEMINI_API_KEY_<NAME>`` if set)."""
    token = _CURRENT_AGENT.set(name)
    try:
        yield
    finally:
        _CURRENT_AGENT.reset(token)


def api_key_for(agent: str | None, settings: dict | None = None) -> tuple[str, str | None]:
    """(key, variable name it came from). Order: GEMINI_API_KEY_<AGENT>, then GEMINI_API_KEY."""
    settings = dotenv_values(ROOT_DIR / ".env") if settings is None else settings
    names = ([f"GEMINI_API_KEY_{agent.upper()}"] if agent else []) + ["GEMINI_API_KEY"]
    for name in names:
        value = (os.environ.get(name, settings.get(name)) or "").strip()
        if value:
            return value, name
    return "", None


def get_llm_client() -> LLMClient | None:
    settings = dotenv_values(ROOT_DIR / ".env")
    mode = (os.environ.get("LOGPULSE_LLM_MODE", settings.get("LOGPULSE_LLM_MODE")) or LLM_MODE)
    model = os.environ.get("GEMINI_MODEL", settings.get("GEMINI_MODEL")) or GEMINI_MODEL
    if mode.strip().lower() == "recorded":
        return RecordedLLMClient(_cache_dir(settings.get("LOGPULSE_OUTPUT_DIR")), model)
    key, _ = api_key_for(_CURRENT_AGENT.get(), settings)
    if mode.strip().lower() == "live" and key:
        return GeminiClient(api_key=key, model=model)
    return None


def _cache_dir(dotenv_output: str | None) -> Path:
    output = os.environ.get("LOGPULSE_OUTPUT_DIR", dotenv_output)
    return Path(output) / "llm_cache" if output else LLM_CACHE_DIR


def _record(client: LLMClient, prompt: str, system: str | None, result: LLMResponse) -> None:
    if isinstance(client, GeminiClient):
        try:
            cache_dir = _cache_dir(dotenv_values(ROOT_DIR / ".env").get("LOGPULSE_OUTPUT_DIR"))
            cache_dir.mkdir(parents=True, exist_ok=True)
            key = prompt_hash(system, prompt, client.model)
            (cache_dir / f"{key}.json").write_text(json.dumps(asdict(result)), encoding="utf-8")
        except OSError:
            # A read-only cache must not discard a usable live response.
            pass


def complete_text(prompt: str, system: str | None = None) -> str | None:
    try:
        client = get_llm_client()
        if client is None:
            return None
        prompt = redact_text(prompt)
        system = redact_text(system) if system is not None else None
        result = client.complete(prompt, system)
        _record(client, prompt, system, result)
        return result.content
    except _PROVIDER_ERRORS:
        return None


def complete_json(prompt: str, schema: type[Model], system: str | None = None) -> Model | None:
    safe_system = redact_text(system) if system is not None else ""
    instruction = f"{safe_system}\n\nReturn only JSON conforming to this schema:\n" + json.dumps(
        schema.model_json_schema(), sort_keys=True
    )
    try:
        client = get_llm_client()
        if client is None:
            return None
        prompt = redact_text(prompt)
        result = client.complete(prompt, instruction, json_mode=True)
        try:
            validated = schema.model_validate_json(result.content)
        except ValidationError:
            if isinstance(client, RecordedLLMClient):
                return None
            repair = (
                f"{prompt}\n\nThe previous response failed schema validation. "
                "Answer the original request again with valid JSON."
            )
            result = client.complete(repair, instruction, json_mode=True)
            validated = schema.model_validate_json(result.content)
        _record(client, prompt, instruction, result)
        return validated
    except _PROVIDER_ERRORS:
        return None
