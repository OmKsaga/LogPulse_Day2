from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from logpulse.agents.advisor import citations, safety, tools
from logpulse.contracts import Anomaly, EvidenceRef, Recommendation, TrialResult, Verdict
from logpulse.io import save_models

NOW = datetime(2017, 5, 16, tzinfo=timezone.utc)


def test_citation_validation_drops_unlinked_claims():
    raw = (
        "Event volume rose. [bgl:1] The database failed. "
        "Latency doubled [openstack:normal1:999]. "
        "The API sent a warning [openstack:normal1:2].\n"
        "I don't have enough evidence to answer."
    )
    assert citations.extract_citations(raw) == ["bgl:1", "openstack:normal1:999", "openstack:normal1:2"]
    clean, ids, removed = citations.validate_answer(raw, {"bgl:1", "openstack:normal1:2"})
    assert ids == ["bgl:1", "openstack:normal1:2"]
    assert removed == 2
    assert clean == (
        "Event volume rose [bgl:1].\nThe API sent a warning [openstack:normal1:2].\n"
        "I don't have enough evidence to answer."
    )


@pytest.fixture
def evidence():
    return EvidenceRef(event_id="bgl:1", timestamp=NOW, component="R02",
                       template_id="t1", level="WARNING", snippet="Peer 192.0.2.1 timed out")


def test_read_only_tools_filter_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "output_path", lambda dataset, source, filename: tmp_path / filename)
    anomaly = Anomaly(
        anomaly_id="a1", dataset="bgl", component="R02", detector="rate_spike",
        window_start=NOW, window_end=NOW + timedelta(minutes=5), metric_name="event_count",
        observed=10, expected=2, score=5, severity="HIGH", summary="Event volume rose",
    )
    trial = TrialResult(
        anomaly_id="a1", verdict=Verdict.CONFIRMED, confidence=0.8, real_score=0.8,
        checks=[], prosecution=[], defense=[], rationale="Fixture verdict",
    )
    save_models(tmp_path / "anomalies.json", [anomaly])
    save_models(tmp_path / "trials.json", [trial])
    assert tools.get_anomalies("bgl", "sample", "R02", NOW) == [anomaly]
    assert tools.get_anomalies("bgl", "sample", start=anomaly.window_end) == []
    assert tools.get_anomalies("bgl", "sample", component="R03") == []
    assert tools.get_trials("bgl", "sample", Verdict.DISMISSED) == []
    assert tools.get_trials("bgl", "sample", Verdict.CONFIRMED) == [trial]
    assert tools.get_incidents("bgl", "sample") == []
    assert tools.get_predictions("bgl", "sample") == []
    assert tools.get_early_warnings("bgl", "sample") == []


def test_data_tools_project_evidence_and_strip_labels(monkeypatch, evidence):
    def load_metrics(dataset, source, *, start, end, components):
        assert (dataset, source, start, end, components) == ("bgl", "full", NOW, None, ["R02"])
        return pd.DataFrame({"event_count": [2], "alert_count": [1], "latency_p95_s": [float("nan")]})

    store = SimpleNamespace(
        get_events_by_ids=lambda ids, source: (ids, source),
        to_evidence=lambda rows: [evidence] if rows == (["bgl:1"], "full") else [],
        load_metrics=load_metrics,
    )
    monkeypatch.setattr(tools, "_data_store", lambda: store)
    [ref] = tools.get_events(["bgl:1"], "full")
    assert ref.event_id == evidence.event_id
    assert ref.snippet == "Peer <IP> timed out"
    assert tools.get_component_metrics("bgl", "full", "R02", NOW, None) == [
        {"event_count": 2, "latency_p95_s": None},
    ]


@pytest.mark.parametrize("change", [
    {"steps": ["kubectl restart service"]}, {"rationale": "password=example"},
    {"confidence": 0.2}, {"evidence": []}, {"blocked": True},
])
def test_safety_replaces_blocked_recommendations(evidence, change):
    rec = _recommendation(evidence).model_copy(update=change)
    result = safety.sanitize_recommendation(rec)
    assert result.blocked and result.requires_human_approval
    assert result.title == "Escalate to on-call"
    assert result.steps == ["Escalate to the on-call engineer for manual review."]
    assert "password=example" not in result.model_dump_json()
    assert "kubectl" not in result.model_dump_json()


def test_safety_preserves_grounded_human_actions(evidence):
    result = safety.sanitize_recommendation(_recommendation(evidence))
    assert result.requires_human_approval and not result.blocked
    assert result.steps == ["Review rack diagnostics."]
    assert result.evidence[0].snippet == "Peer <IP> timed out"


def _recommendation(evidence):
    return Recommendation(
        recommendation_id="r1", target_id="p1", title="Investigate rack warnings",
        steps=["Review rack diagnostics."], rationale="Warnings increased.",
        expected_impact="Confirm the cause.", risk="LOW", confidence=0.8,
        requires_human_approval=False, evidence=[evidence],
    )
