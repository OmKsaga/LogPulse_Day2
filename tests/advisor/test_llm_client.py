import json

import httpx
import pytest
from pydantic import BaseModel

from logpulse.llm import client, gemini


class Answer(BaseModel):
    rationale: str


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(client, "ROOT_DIR", tmp_path)
    monkeypatch.setenv("LOGPULSE_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def test_off_and_missing_key(monkeypatch):
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "off")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert client.complete_text("hello") is None
    assert client.complete_json("hello", Answer) is None
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "live")
    monkeypatch.delenv("GEMINI_API_KEY")
    assert client.get_llm_client() is None


def test_recorded_text_and_cache_miss(monkeypatch, tmp_path):
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "recorded")
    key = client.prompt_hash(None, "hello", "test-model")
    cache = tmp_path / "llm_cache"
    cache.mkdir()
    (cache / f"{key}.json").write_text(json.dumps({"content": "hello back"}), encoding="utf-8")
    assert client.complete_text("hello") == "hello back"
    assert client.complete_text("missing") is None


@pytest.mark.parametrize("second_response", ['{"rationale": "fixed"}', '{"wrong": true}'])
def test_json_repair_and_replay(monkeypatch, second_response):
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "live")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    responses = iter(["invalid JSON", second_response])
    requests = []

    def complete(self, prompt, system_instruction=None, json_mode=False):
        requests.append((prompt, system_instruction, json_mode))
        return gemini.LLMResponse(next(responses))

    monkeypatch.setattr(gemini.GeminiClient, "complete", complete)
    expected = Answer(rationale="fixed") if "rationale" in second_response else None
    assert client.complete_json("explain", Answer) == expected
    assert len(requests) == 2
    assert all(json_mode and '"rationale"' in system for _, system, json_mode in requests)
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "recorded")
    assert client.complete_json("explain", Answer) == expected
    assert len(requests) == 2


def test_gemini_retries_and_reads_response(monkeypatch):
    requests = []
    delays = []

    def handle(request):
        requests.append(request)
        if len(requests) <= 2:
            return httpx.Response(429 if len(requests) == 1 else 503)
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [
                {"text": "hidden", "thought": True}, {"text": "{}"},
            ]}}],
            "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2},
        })

    http_client = httpx.Client(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(gemini.httpx, "Client", lambda **kwargs: http_client)
    monkeypatch.setattr(gemini, "sleep", delays.append)
    result = gemini.GeminiClient("test-key", "test-model").complete("prompt", "system", True)

    assert result == gemini.LLMResponse("{}", 3, 2)
    assert delays == [0.5, 1.0]
    assert requests[-1].headers["x-goog-api-key"] == "test-key"
    body = json.loads(requests[-1].content)
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["systemInstruction"]["parts"] == [{"text": "system"}]
