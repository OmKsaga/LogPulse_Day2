from datetime import datetime, timezone

import pytest

from logpulse.agents.advisor import qa, tools
from logpulse.agents.advisor.citations import extract_citations
from logpulse.contracts import (
    CorrelatedIncident, EvidenceRef, Prediction, Recommendation, RootCause, TrialResult,
)
from logpulse.io import save_models

NOW = datetime(2005, 11, 27, tzinfo=timezone.utc)


@pytest.fixture
def qa_artifacts(tmp_path, monkeypatch):
    def path(dataset, source, filename):
        return tmp_path / dataset / source / filename

    monkeypatch.setattr(tools, "output_path", path)
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "off")
    refs = {
        component: EvidenceRef(event_id=f"bgl:{idx}", timestamp=NOW, component=component,
                               template_id="bgl_T1", level="WARNING", snippet="raw-only-marker")
        for idx, component in enumerate(("R03", "R04"), 1)
    }
    predictions = [
        Prediction(prediction_id=component, dataset="bgl", component=component, as_of=NOW,
                   risk_score=risk, risk_level="HIGH", explanation="Elevated", evidence=[ref],
                   ttf_lower_minutes=8, ttf_upper_minutes=19)
        for (component, ref), risk in zip(refs.items(), (0.72, 0.9))
    ]
    rec = Recommendation(
        recommendation_id="rec1", target_id="R03", title="Review rack",
        steps=["Inspect the rack diagnostics."], rationale="Investigate the warnings",
        expected_impact="Confirm the scope", risk="LOW", confidence=0.8, evidence=[refs["R03"]],
    )
    trial = TrialResult(
        anomaly_id="alert-1", verdict="DISMISSED", confidence=0.7, real_score=0.2,
        checks=[], prosecution=[], defense=[], rationale="Brief anomaly", evidence=[refs["R03"]],
    )
    save_models(path("bgl", "sample", "predictions.json"), predictions)
    save_models(path("bgl", "sample", "recommendations.json"), [rec])
    save_models(path("bgl", "sample", "trials.json"), [trial])
    os_ref = refs["R03"].model_copy(update={"event_id": "openstack:abnormal:1", "component": "nova-compute"})
    save_models(path("openstack", "sample", "incidents.json"), [
        CorrelatedIncident(
            incident_id="inc1", dataset="openstack", start=NOW, end=NOW,
            components=["nova-compute"], anomaly_ids=[],
            root_causes=[RootCause(component="nova-compute", score=0.8,
                                   explanation="Compute warnings", evidence=[os_ref])],
        ),
    ])


def test_demo_questions_use_saved_data_offline(qa_artifacts):
    result = qa.answer_question("Why is R03 at risk and what should I do?", "bgl", "sample")
    assert "72%" in result.answer and "What next" in result.answer
    assert "R04" not in result.answer
    assert result.cited_event_ids == ["bgl:1"]
    assert all(extract_citations(line) == ["bgl:1"] for line in result.answer.splitlines())
    assert len(result.recommendations) == 1
    dismissed = qa.answer_question("Which alerts were false alarms?", "bgl", "sample")
    assert "dismissed" in dismissed.answer and dismissed.cited_event_ids == ["bgl:1"]
    assert "R04" in qa.answer_question("What will fail next?", "bgl", "sample").answer
    cause = qa.answer_question("What caused the nova-compute incident?", "openstack", "sample")
    assert "likely cause" in cause.answer and cause.cited_event_ids == ["openstack:abnormal:1"]


def test_llm_claim_validation_and_fallback(qa_artifacts, monkeypatch):
    def complete(prompt, system):
        assert "raw-only-marker" not in prompt
        return "Risk is elevated [bgl:1]. An unsupported claim [bgl:999]."

    monkeypatch.setattr(qa, "complete_text", complete)
    result = qa.answer_question("Why is R03 at risk?", "bgl", "sample")
    assert result.answer == "Risk is elevated [bgl:1]."
    assert result.unsupported_claims_removed == 1
    monkeypatch.setattr(qa, "complete_text", lambda *args, **kwargs: "Made up [bgl:999].")
    fallback = qa.answer_question("Why is R03 at risk?", "bgl", "sample")
    assert "72%" in fallback.answer
    assert fallback.unsupported_claims_removed == 1


def test_unknown_component_abstains(qa_artifacts):
    result = qa.answer_question("Why is R99 at risk?", "bgl", "sample")
    assert result.answer == "I don't have enough evidence to answer."
    assert result.cited_event_ids == result.recommendations == []
