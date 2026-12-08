"""Smoke tests for shared contracts (Person 2: instantiate; Person 4: JSON round trip)."""
from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel

from logpulse import contracts as c
from logpulse.io import load_models, save_models
from logpulse.contracts import (
    AdvisorAnswer,
    AgentName,
    Anomaly,
    CheckResult,
    CorrelatedIncident,
    CorrelationEdge,
    DetectorType,
    EarlyWarning,
    EvidenceRef,
    PatternMatch,
    Prediction,
    Recommendation,
    RiskLevel,
    RootCause,
    RouteDecision,
    Severity,
    TimelineEvent,
    TrialResult,
    Verdict,
)


def test_contracts_instantiate() -> None:
    now = datetime(2005, 6, 3, 12, 0, tzinfo=timezone.utc)
    ev = EvidenceRef(
        event_id="bgl:1",
        timestamp=now,
        component="R02",
        template_id="bgl_T1",
        level="INFO",
        snippet="instruction cache parity error corrected",
    )
    anom = Anomaly(
        anomaly_id="bgl:rate_spike:R02:20050603T1200",
        dataset="bgl",
        component="R02",
        detector=DetectorType.RATE_SPIKE,
        window_start=now,
        window_end=now,
        metric_name="error_count",
        observed=47.0,
        expected=3.0,
        score=9.1,
        severity=Severity.CRITICAL,
        template_ids=["bgl_T1"],
        summary="R02 error_count 47 vs typical 3 (z=9.1) at 12:00",
        evidence=[ev],
    )
    ew = EarlyWarning(
        signal_id="bgl:corrected_error_trend:corrected_error_count",
        dataset="bgl",
        detector=DetectorType.CORRECTED_ERROR_TREND,
        metric_name="corrected_error_count",
        support=5,
        precision=0.6,
        median_lead_minutes=20.0,
        description="Rising corrected errors",
        examples=[ev],
    )
    chk = CheckResult(
        name="seasonality",
        points_to_real=True,
        weight=0.2,
        detail="Unusual for this hour",
        value=0.95,
    )
    tr = TrialResult(
        anomaly_id=anom.anomaly_id,
        verdict=Verdict.CONFIRMED,
        confidence=0.8,
        real_score=0.8,
        checks=[chk],
        prosecution=["Unusual hour"],
        defense=[],
        rationale="Confirmed",
        evidence=[ev],
    )
    inc = CorrelatedIncident(
        incident_id="inc:bgl:20050603T1200:1",
        dataset="bgl",
        start=now,
        end=now,
        components=["R02"],
        anomaly_ids=[anom.anomaly_id],
        edges=[CorrelationEdge(source="R02", target="R04", lag_seconds=60.0, strength=0.8, method="lagged_xcorr")],
        root_causes=[RootCause(component="R02", score=0.9, explanation="First to fail", evidence=[ev])],
        timeline=[TimelineEvent(timestamp=now, component="R02", kind="anomaly", ref_id=anom.anomaly_id, label="spike")],
    )
    pred = Prediction(
        prediction_id="pred:bgl:R02:20050603T1200",
        dataset="bgl",
        component="R02",
        as_of=now,
        risk_score=0.8,
        risk_level=RiskLevel.HIGH,
        ttf_minutes=15.0,
        ttf_lower_minutes=8.0,
        ttf_upper_minutes=22.0,
        matched_pattern=PatternMatch(
            pattern_id="pat:1",
            steps=["bgl_T1"],
            steps_matched=1,
            historical_failure_rate=0.7,
            support=4,
        ),
        explanation="Pattern matched",
        evidence=[ev],
    )
    rec = Recommendation(
        recommendation_id="rec:1",
        target_id=inc.incident_id,
        title="Inspect R02",
        steps=["Check node hardware logs"],
        rationale="Parity errors rising",
        expected_impact="Prevent crash",
        risk=RiskLevel.MEDIUM,
        confidence=0.75,
        evidence=[ev],
    )
    rd = RouteDecision(at_node="advisor_route", next_node="oracle", reason="Confirmed anomalies")
    ans = AdvisorAnswer(
        question="What happened?",
        answer="R02 had an error spike.",
        agents_consulted=[AgentName.SENTINEL],
        cited_event_ids=["bgl:1"],
        recommendations=[rec],
    )
    assert anom.severity == Severity.CRITICAL
    assert ew.support == 5
    assert tr.verdict == Verdict.CONFIRMED
    assert pred.risk_level == RiskLevel.HIGH
    assert rd.next_node == "oracle"
    assert ans.cited_event_ids == ["bgl:1"]


def test_shared_models_round_trip(tmp_path):
    timestamp = datetime(2005, 6, 3, tzinfo=timezone.utc)
    evidence = c.EvidenceRef(event_id="bgl:1", timestamp=timestamp, component="R02",
                             template_id="bgl_T1", level="INFO", snippet="Corrected error")
    anomaly = c.Anomaly(
        anomaly_id="a1", dataset="bgl", component="R02", detector=c.DetectorType.RATE_SPIKE,
        window_start=timestamp, window_end=timestamp, metric_name="event_count",
        observed=10, expected=2, score=5, severity=c.Severity.HIGH,
        summary="Event count rose", evidence=[evidence],
    )
    warning = c.EarlyWarning(signal_id="w1", dataset="bgl", detector=anomaly.detector,
                             support=2, precision=0.5, median_lead_minutes=5,
                             description="Event count rises", examples=[evidence])
    check = c.CheckResult(name="persistence", points_to_real=True, weight=1, detail="Repeated")
    trial = c.TrialResult(anomaly_id="a1", verdict=c.Verdict.CONFIRMED, confidence=0.8,
                          real_score=0.8, checks=[check], prosecution=["Repeated"],
                          defense=[], rationale="Persistent", evidence=[evidence])
    timeline = c.TimelineEvent(timestamp=timestamp, component="R02", kind="log",
                                ref_id=evidence.event_id, label="Corrected error")
    edge = c.CorrelationEdge(source="R02", target="R03", lag_seconds=10, strength=0.8,
                             method="co_occurrence")
    cause = c.RootCause(component="R02", score=0.8, explanation="Earliest signal",
                        evidence=[evidence])
    incident = c.CorrelatedIncident(incident_id="i1", dataset="bgl", start=timestamp,
                                    end=timestamp, components=["R02"], anomaly_ids=["a1"],
                                    edges=[edge], root_causes=[cause], timeline=[timeline])
    match = c.PatternMatch(pattern_id="m1", steps=["bgl_T1"], steps_matched=1,
                           historical_failure_rate=0.8, support=2)
    prediction = c.Prediction(prediction_id="p1", dataset="bgl", component="R02",
                              as_of=timestamp, risk_score=0.8, risk_level=c.RiskLevel.HIGH,
                              matched_pattern=match, incident_id="i1",
                              explanation="Pattern matched", evidence=[evidence])
    recommendation = c.Recommendation(
        recommendation_id="r1", target_id="p1", title="Review rack health",
        steps=["Inspect rack diagnostics"], rationale="Repeated corrected errors",
        expected_impact="Confirm hardware health", risk=c.RiskLevel.LOW, confidence=0.8,
        evidence=[evidence],
    )
    route = c.RouteDecision(at_node="advisor_route", next_node="oracle", reason="Confirmed")
    answer = c.AdvisorAnswer(question="Where is the risk?", answer="R02 [bgl:1]",
                             agents_consulted=[c.AgentName.ORACLE], cited_event_ids=["bgl:1"],
                             recommendations=[recommendation])

    pattern = c.FailurePattern(pattern_id="fp1", dataset="bgl", steps=["t1", "t2"],
                               step_labels=["First", "Second"], support=2, failure_rate=0.8,
                               median_lead_minutes=4, examples=[evidence])
    health = c.ComponentHealth(dataset="bgl", component="R02", as_of=timestamp, status="at_risk",
                               risk_score=0.8, risk_level=c.RiskLevel.HIGH, summary="Pattern matched")
    graph_node = c.GraphNode(node_id="R02", kind="component", label="Rack R02")
    graph_edge = c.GraphEdge(source="R02", target="a1", kind="evidence")
    graph = c.EvidenceGraph(incident_id="i1", dataset="bgl", nodes=[graph_node], edges=[graph_edge])
    frame = c.ReplayFrame(dataset="bgl", incident_id="i1", as_of=timestamp,
                          minutes_to_incident=-5, predictions=[prediction], headline="Risk rising")
    scenario = c.DemoScenario(dataset="bgl", source="sample", incident_id="i1", component="R02",
                              incident_start=timestamp, replay_start=timestamp, replay_end=timestamp,
                              reason="Precursor visible")
    scorecard = c.Scorecard(dataset="bgl", source="sample", incidents_in_test=1, predictions=1,
                            precision=1, recall=1, warned_share=1, false_alarms_sentinel_only=1,
                            false_alarms_after_skeptic=0, false_alarm_reduction=1,
                            real_alerts_dismissed=0)
    models = [evidence, anomaly, warning, check, trial, timeline, edge, cause, incident,
              match, prediction, recommendation, route, answer, pattern, health, graph_node,
              graph_edge, graph, frame, scenario, scorecard]
    assert {type(model) for model in models} == {
        value for value in vars(c).values()
        if isinstance(value, type) and issubclass(value, BaseModel) and value is not BaseModel
    }
    for model in models:
        path = tmp_path / f"{type(model).__name__}.json"
        assert save_models(path, [model]) == path
        assert load_models(path, type(model)) == [model]
