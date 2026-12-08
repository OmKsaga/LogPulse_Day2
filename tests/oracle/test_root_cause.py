"""Day 2 Phase 4 & 6 tests (Person 3): root-cause ranking and evidence graph in oracle/root_cause.py."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import networkx as nx
import pandas as pd
import pytest

from logpulse.agents.oracle.correlation import graph_to_edges, group_into_incidents
import logpulse.agents.oracle.root_cause as rc_mod
from logpulse.agents.oracle.root_cause import (
    EvidenceGraph,
    ROOT_WEIGHTS,
    RootCauseText,
    build_evidence_graph,
    explain_root_cause_with_llm,
    rank_root_causes,
)
from logpulse.contracts import (
    Anomaly,
    DetectorType,
    EvidenceRef,
    Prediction,
    RiskLevel,
    RootCause,
    Severity,
)
from logpulse.io import load_models, save_models

BASE = datetime(2005, 11, 22, 2, 50, 0, tzinfo=timezone.utc)


def _make_anom(
    comp: str,
    offset_min: float,
    severity: Severity,
    template_id: str = "bgl_T199",
) -> Anomaly:
    ws = BASE + timedelta(minutes=offset_min)
    we = ws + timedelta(minutes=5)
    ev = EvidenceRef(
        event_id=f"bgl:anom_{comp}",
        timestamp=ws + timedelta(seconds=15),
        component=comp,
        template_id=template_id,
        level="ERROR",
        snippet=f"Fallback anomaly evidence on {comp}",
    )
    return Anomaly(
        anomaly_id=f"bgl:error_burst:{comp}:{ws:%Y%m%dT%H%M}",
        dataset="bgl",
        component=comp,
        detector=DetectorType.ERROR_BURST,
        window_start=ws,
        window_end=we,
        metric_name="error_count",
        observed=155.0,
        expected=0.0,
        score=9.5 if severity == Severity.CRITICAL else 6.0,
        severity=severity,
        template_ids=[template_id],
        summary=f"Error spike on {comp}",
        evidence=[ev],
    )


def _make_events() -> pd.DataFrame:
    rows = []
    # R03: 6 FATAL lines of bgl_T199 and 1 ERROR line of bgl_T12 -> dominant template bgl_T199, 5 evidence refs
    for i in range(6):
        rows.append(
            {
                "event_id": f"bgl:{100 + i}",
                "timestamp": BASE + timedelta(seconds=10 * i + 5),
                "component": "R03",
                "template_id": "bgl_T199",
                "level": "FATAL",
                "message": f"ciod: failed to read message prefix ({i})",
                "is_alert": True,
                "alert_type": "APPREAD",
            }
        )
    rows.append(
        {
            "event_id": "bgl:199",
            "timestamp": BASE + timedelta(seconds=90),
            "component": "R03",
            "template_id": "bgl_T12",
            "level": "ERROR",
            "message": "secondary error",
            "is_alert": True,
            "alert_type": "KERNDTLB",
        }
    )
    # R06: 2 ERROR lines of bgl_T55 at +5 min
    for i in range(2):
        rows.append(
            {
                "event_id": f"bgl:{200 + i}",
                "timestamp": BASE + timedelta(minutes=5, seconds=20 * i),
                "component": "R06",
                "template_id": "bgl_T55",
                "level": "ERROR",
                "message": f"data TLB error ({i})",
                "is_alert": True,
                "alert_type": "KERNDTLB",
            }
        )
    # R20: only INFO lines in events -> must fall back to anomaly.evidence!
    rows.append(
        {
            "event_id": "bgl:300",
            "timestamp": BASE + timedelta(minutes=10, seconds=5),
            "component": "R20",
            "template_id": "bgl_T1",
            "level": "INFO",
            "message": "parity corrected",
            "is_alert": False,
            "alert_type": None,
        }
    )
    return pd.DataFrame(rows)


def test_rank_root_causes_ranks_earliest_leader_first_with_evidence_and_explanations():
    assert pytest.approx(sum(ROOT_WEIGHTS.values())) == 1.0

    a_r03 = _make_anom("R03", offset_min=0, severity=Severity.CRITICAL, template_id="bgl_T199")
    a_r06 = _make_anom("R06", offset_min=5, severity=Severity.HIGH, template_id="bgl_T55")
    a_r20 = _make_anom("R20", offset_min=10, severity=Severity.MEDIUM, template_id="bgl_T77")
    anomalies = [a_r20, a_r06, a_r03]

    incident = group_into_incidents(anomalies)[0]
    assert set(incident.components) == {"R03", "R06", "R20"}

    graph = nx.DiGraph()
    graph.add_nodes_from(["R03", "R06", "R20"])
    graph.add_edge("R03", "R06", lag_seconds=300.0, strength=0.88, method="lagged_xcorr")
    graph.add_edge("R03", "R20", lag_seconds=600.0, strength=0.82, method="lagged_xcorr")

    events = _make_events()
    roots = rank_root_causes(incident, graph, events, anomalies, top_k=3)

    assert len(roots) == 3
    assert [r.component for r in roots] == ["R03", "R06", "R20"]
    assert roots[0].score > roots[1].score > roots[2].score
    assert all(0.0 <= r.score <= 1.0 for r in roots)

    # R03: earliest=1.0, reversed PageRank top=1.0, CRITICAL=1.0 -> score = 1.0
    top = roots[0]
    assert top.score == pytest.approx(1.0)
    assert top.template_id == "bgl_T199"
    assert len(top.evidence) == 5  # capped at first 5 FATAL/ERROR lines from events
    assert [e.event_id for e in top.evidence] == [f"bgl:{100 + i}" for i in range(5)]
    assert "earliest anomaly" in top.explanation
    assert "leads R06, R20" in top.explanation
    assert "CRITICAL" in top.explanation and "bgl_T199" in top.explanation

    # Every root cause carries real evidence (R20 falls back to anomaly.evidence since events had only INFO)
    assert all(len(r.evidence) >= 1 for r in roots)
    assert roots[2].evidence[0].event_id == "bgl:anom_R20"


def test_rank_root_causes_zero_edges_gives_zero_pagerank_and_respects_top_k():
    a1 = _make_anom("R01", offset_min=0, severity=Severity.CRITICAL)
    a2 = _make_anom("R02", offset_min=10, severity=Severity.MEDIUM)
    inc = group_into_incidents([a1, a2])[0]

    empty_graph = nx.DiGraph()
    empty_graph.add_nodes_from(["R01", "R02"])

    roots = rank_root_causes(inc, empty_graph, pd.DataFrame(), [a1, a2], top_k=3)
    assert len(roots) == 2
    # R01: 0.40 * 1.0 (earliest) + 0.35 * 0.0 (no edges) + 0.25 * 1.0 (CRITICAL) = 0.65
    assert roots[0].component == "R01" and roots[0].score == pytest.approx(0.65)
    # R02: 0.40 * 0.0 (last) + 0.35 * 0.0 (no edges) + 0.25 * 0.4 (MEDIUM) = 0.10
    assert roots[1].component == "R02" and roots[1].score == pytest.approx(0.10)
    assert "pagerank=0.00" in roots[0].explanation

    assert len(rank_root_causes(inc, empty_graph, pd.DataFrame(), [a1, a2], top_k=1)) == 1


def test_rank_root_causes_anti_leakage_and_json_round_trip(tmp_path):
    a_r03 = _make_anom("R03", offset_min=0, severity=Severity.CRITICAL)
    a_r06 = _make_anom("R06", offset_min=5, severity=Severity.HIGH)
    inc = group_into_incidents([a_r03, a_r06])[0]
    g = nx.DiGraph()
    g.add_edge("R03", "R06", lag_seconds=300.0, strength=0.9, method="lagged_xcorr")

    events = _make_events()
    r_base = rank_root_causes(inc, g, events, [a_r03, a_r06])
    r_clean = rank_root_causes(inc, g, events.drop(columns=["is_alert", "alert_type"]), [a_r03, a_r06])
    r_poisoned = rank_root_causes(inc, g, events.assign(is_alert=False, alert_type="CHEAT"), [a_r03, a_r06])
    assert r_base == r_clean == r_poisoned

    out = tmp_path / "roots.json"
    save_models(out, r_base)
    assert load_models(out, RootCause) == r_base


# --------------------------------------------------- Phase 6: evidence graph

def test_build_evidence_graph_nodes_edges_invariants_and_round_trip(tmp_path):
    a_r03 = _make_anom("R03", offset_min=0, severity=Severity.CRITICAL, template_id="bgl_T199")
    a_r06 = _make_anom("R06", offset_min=5, severity=Severity.HIGH, template_id="bgl_T55")
    a_r20 = _make_anom("R20", offset_min=10, severity=Severity.MEDIUM, template_id="bgl_T77")
    anomalies = [a_r03, a_r06, a_r20]

    graph = nx.DiGraph()
    graph.add_edge("R03", "R06", lag_seconds=300.0, strength=0.88, method="lagged_xcorr")
    graph.add_edge("R03", "R20", lag_seconds=600.0, strength=0.82, method="lagged_xcorr")

    raw_inc = group_into_incidents(anomalies)[0]
    corr_edges = graph_to_edges(graph)
    roots = rank_root_causes(raw_inc, graph, _make_events(), anomalies, top_k=3)
    incident = raw_inc.model_copy(update={"edges": corr_edges, "root_causes": roots})

    pred = Prediction(
        prediction_id="pred:bgl:R03:20051122T0255",
        dataset="bgl",
        component="R03",
        as_of=BASE + timedelta(minutes=5),
        risk_score=0.72,
        risk_level=RiskLevel.HIGH,
        ttf_minutes=12.0,
        ttf_lower_minutes=8.0,
        ttf_upper_minutes=19.0,
        explanation="Failure pattern matched on R03",
        evidence=a_r03.evidence,
    )

    eg = build_evidence_graph(incident, anomalies, predictions=[pred], max_events_per_anomaly=3)
    assert eg.incident_id == incident.incident_id
    assert eg.dataset == "bgl"

    # Invariant 1: unique node_ids and every edge endpoint is an existing node
    node_ids = [n.node_id for n in eg.nodes]
    assert len(node_ids) == len(set(node_ids))
    node_set = set(node_ids)
    for edge in eg.edges:
        assert edge.source in node_set, f"dangling source {edge.source}"
        assert edge.target in node_set, f"dangling target {edge.target}"

    # Invariant 2: exactly one is_root node, matching the #1 ranked root cause (R03)
    root_nodes = [n for n in eg.nodes if n.is_root]
    assert len(root_nodes) == 1
    assert root_nodes[0].node_id == "R03"
    assert root_nodes[0].kind == "component"
    assert "root, 1.00" in root_nodes[0].label

    # All 4 node kinds and all 5 edge kinds present with expected labels
    assert {n.kind for n in eg.nodes} == {"component", "anomaly", "event", "prediction"}
    assert {e.kind for e in eg.edges} == {
        "correlates",
        "observed_on",
        "evidence",
        "predicts",
        "precedes",
    }
    pred_node = next(n for n in eg.nodes if n.kind == "prediction")
    assert pred_node.label == "risk 72%, 8–19 min"
    anom_node = next(n for n in eg.nodes if n.node_id == a_r03.anomaly_id)
    assert anom_node.label == "error burst 155 vs 0" and anom_node.severity == "CRITICAL"

    out = tmp_path / "evidence_graphs.json"
    save_models(out, [eg])
    assert load_models(out, EvidenceGraph) == [eg]


def test_build_evidence_graph_enforces_small_size_caps():
    """Caps graph to <= 10 anomalies, <= max_events_per_anomaly events each, and <= 10 precedes edges."""
    many_anoms: list[Anomaly] = []
    for idx in range(15):
        comp = f"R{idx % 4:02d}"
        ws = BASE + timedelta(minutes=idx)
        evs = [
            EvidenceRef(
                event_id=f"bgl:ev_{idx}_{k}",
                timestamp=ws + timedelta(seconds=k),
                component=comp,
                template_id="bgl_T199",
                level="FATAL",
                snippet="err",
            )
            for k in range(6)
        ]
        many_anoms.append(
            Anomaly(
                anomaly_id=f"bgl:error_burst:{comp}:{idx:02d}",
                dataset="bgl",
                component=comp,
                detector=DetectorType.ERROR_BURST,
                window_start=ws,
                window_end=ws + timedelta(minutes=5),
                metric_name="error_count",
                observed=50.0 + idx,
                expected=1.0,
                score=5.0 + idx,
                severity=Severity.HIGH,
                summary="burst",
                evidence=evs,
            )
        )

    inc = group_into_incidents(many_anoms, gap_minutes=60)[0]
    eg = build_evidence_graph(inc, many_anoms, max_events_per_anomaly=2)

    anom_nodes = [n for n in eg.nodes if n.kind == "anomaly"]
    ev_edges = [e for e in eg.edges if e.kind == "evidence"]
    prec_edges = [e for e in eg.edges if e.kind == "precedes"]

    assert len(anom_nodes) == 10
    assert len(ev_edges) <= 10 * 2
    assert len(prec_edges) <= 10
    assert sum(1 for n in eg.nodes if n.is_root) == 1
    node_set = {n.node_id for n in eg.nodes}
    assert all(e.source in node_set and e.target in node_set for e in eg.edges)


# ------------------------------------ Phase 7: LLM root-cause explanation

def test_explain_root_cause_with_llm_off_fallback_redaction_and_citation_guard(monkeypatch):
    a_r03 = _make_anom("R03", offset_min=0, severity=Severity.CRITICAL)
    a_r06 = _make_anom("R06", offset_min=5, severity=Severity.HIGH)
    g = nx.DiGraph()
    g.add_edge("R03", "R06", lag_seconds=300.0, strength=0.88, method="lagged_xcorr")
    raw_inc = group_into_incidents([a_r03, a_r06])[0]
    roots = rank_root_causes(raw_inc, g, _make_events(), [a_r03, a_r06])
    inc = raw_inc.model_copy(update={"edges": graph_to_edges(g), "root_causes": roots})

    # Inject an IPv4 address and UUID into evidence snippet to verify prompt redaction
    sensitive_ev = roots[0].evidence[0].model_copy(
        update={
            "snippet": "Control socket 172.16.96.116 failed on b9000564-fe1a-409b-b8cc-1e88b294cd1d"
        }
    )
    top_root = roots[0].model_copy(update={"evidence": [sensitive_ev, *roots[0].evidence[1:]]})

    # 1. LOGPULSE_LLM_MODE=off -> never invokes complete_json, returns root unchanged
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "off")
    monkeypatch.setattr(
        rc_mod,
        "_resolve_complete_json",
        lambda: (lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not be called"))),
    )
    assert explain_root_cause_with_llm(inc, top_root) == top_root

    # 2. Provider returns None -> returns root unchanged
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "live")
    monkeypatch.setattr(rc_mod, "_resolve_complete_json", lambda: (lambda *a, **kw: None))
    assert explain_root_cause_with_llm(inc, top_root) == top_root

    # 3. Valid RootCauseText -> redacts prompt, sanitizes hallucinated citations, preserves score/evidence
    captured_prompts: list[str] = []

    def fake_complete(prompt: str, schema: type, system: str | None = None):
        assert schema is RootCauseText
        captured_prompts.append(prompt)
        return RootCauseText(
            explanation=(
                f"R03 initiated the cascade 5 minutes before R06 with ciod socket failures "
                f"[{sensitive_ev.event_id}] [bgl:999999_fake]."
            )
        )

    monkeypatch.setattr(rc_mod, "_resolve_complete_json", lambda: fake_complete)
    rewritten = explain_root_cause_with_llm(inc, top_root, anomalies=[a_r03, a_r06])

    assert len(captured_prompts) == 1
    assert "172.16.96.116" not in captured_prompts[0] and "<IP>" in captured_prompts[0]
    assert "b9000564-fe1a-409b-b8cc-1e88b294cd1d" not in captured_prompts[0]
    assert f"[{sensitive_ev.event_id}]" in rewritten.explanation
    assert "999999_fake" not in rewritten.explanation
    assert rewritten.component == top_root.component
    assert rewritten.score == top_root.score
    assert rewritten.template_id == top_root.template_id
    assert rewritten.evidence == top_root.evidence
