from datetime import datetime, timezone

import pytest

from logpulse.agents.advisor import agent
from logpulse.agents.advisor.prompts import RecommendationText, evidence_packet
from logpulse.contracts import EvidenceRef, Prediction, Recommendation
from logpulse.graph import nodes, run
from logpulse.io import load_models
from logpulse.llm import client

NOW = datetime(2005, 11, 27, tzinfo=timezone.utc)


@pytest.fixture
def forecast():
    return Prediction(
        prediction_id="p1", dataset="bgl", component="R06", as_of=NOW,
        risk_score=0.9, risk_level="HIGH", explanation="Corrected errors rose",
        evidence=[EvidenceRef(event_id="bgl:17", timestamp=NOW, component="R06",
                              template_id="t1", level="WARNING", snippet="DDR parity error from 192.0.2.1")],
    )


def test_advisor_graph_binding_writes_offline_recommendations(tmp_path, monkeypatch, forecast):
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "off")
    monkeypatch.setattr(run, "output_path", lambda dataset, source, filename: tmp_path / filename)
    state = {"dataset": "bgl", "predictions": [forecast]}
    update = nodes.advisor_recommend(state)
    [rec] = update["recommendations"]
    assert rec.recommendation_id == "rec:p1:bgl.memory_hardware"
    assert "192.0.2.1" not in rec.model_dump_json()
    assert run.save_outputs("bgl", "sample", update) == [tmp_path / "recommendations.json"]
    assert load_models(tmp_path / "recommendations.json", Recommendation) == [rec]


@pytest.mark.parametrize("rationale, accepted", [
    ("Corrected DDR errors warrant hardware diagnostics [bgl:17].", True),
    ("No matching citation [bgl:999].", False),
    ("Run sudo shutdown [bgl:17].", False),
])
def test_enrichment_requires_safe_cited_wording(monkeypatch, forecast, rationale, accepted):
    original = agent.recommend_for_state({"dataset": "bgl", "predictions": [forecast]})[0]

    def complete(prompt, schema, system):
        assert "192.0.2.1" not in prompt
        assert schema is RecommendationText
        return RecommendationText(rationale=rationale, expected_impact="Unsupported impact claim.")

    monkeypatch.setattr(agent, "complete_json", complete)
    revised = agent.enrich_with_llm(original, None, forecast)
    if accepted:
        assert revised == original.model_copy(update={"rationale": rationale})
    else:
        assert revised == original


def test_agent_uses_advisor_context_and_caps_enrichment(monkeypatch, forecast):
    calls = []
    def complete(*args, **kwargs):
        calls.append(client._CURRENT_AGENT.get())
        return None

    monkeypatch.setattr(agent, "complete_json", complete)
    predictions = [forecast.model_copy(update={"prediction_id": f"p{i}"}) for i in range(8)]
    update = nodes.advisor_recommend({"dataset": "bgl", "predictions": predictions})
    assert len(update["recommendations"]) == 5
    assert calls == ["advisor"] * 5
    assert evidence_packet(forecast.evidence, limit=0) == ""
