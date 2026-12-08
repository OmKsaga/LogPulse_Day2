"""Day 2 Phase 5 tests (Person 3): Oracle agent node, predictions hook, error safety, and CLI."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from importlib import reload

import pytest

import logpulse.agents.oracle.agent as oracle_agent_mod
from logpulse.agents.oracle.agent import (
    EvidenceGraph,
    main,
    oracle_analyze,
    oracle_correlate,
    run_oracle,
)
from logpulse.contracts import (
    Anomaly,
    CorrelatedIncident,
    DetectorType,
    EvidenceRef,
    PipelineState,
    Prediction,
    RiskLevel,
    Severity,
    TrialResult,
    Verdict,
)
from logpulse.io import load_models, save_json, save_models

BASE = datetime(2005, 11, 22, 14, 0, 0, tzinfo=timezone.utc)


def _toy_anomaly(comp: str, offset_min: float, severity: Severity) -> Anomaly:
    ws = BASE + timedelta(minutes=offset_min)
    we = ws + timedelta(minutes=5)
    ev = EvidenceRef(
        event_id=f"bgl:{comp}_{int(offset_min)}",
        timestamp=ws + timedelta(seconds=10),
        component=comp,
        template_id="bgl_T199",
        level="FATAL",
        snippet=f"Fatal error on {comp}",
    )
    return Anomaly(
        anomaly_id=f"bgl:error_burst:{comp}:{ws:%Y%m%dT%H%M}",
        dataset="bgl",
        component=comp,
        detector=DetectorType.ERROR_BURST,
        window_start=ws,
        window_end=we,
        metric_name="error_count",
        observed=80.0,
        expected=1.0,
        score=9.2 if severity == Severity.CRITICAL else 6.1,
        severity=severity,
        template_ids=["bgl_T199"],
        summary=f"Error burst on {comp}",
        evidence=[ev],
    )


def test_run_oracle_empty_confirmed_returns_three_empty_keys():
    state: PipelineState = {
        "dataset": "bgl",
        "source": "toy_nonexistent",
        "window_end": BASE + timedelta(hours=1),
        "anomalies": [],
        "confirmed": [],
    }
    out = run_oracle(state)
    assert out == {
        "incidents": [],
        "predictions": [],
        "evidence_graphs": [],
    }


def test_run_oracle_on_toy_state_populates_incidents_and_integrates_predictions(
    tmp_path, monkeypatch
):
    a_r01 = _toy_anomaly("R01", offset_min=0, severity=Severity.CRITICAL)
    a_r02 = _toy_anomaly("R02", offset_min=5, severity=Severity.HIGH)

    fake_pred = Prediction(
        prediction_id="pred:bgl:R01:20051122T1410",
        dataset="bgl",
        component="R01",
        as_of=BASE + timedelta(minutes=10),
        risk_score=0.82,
        risk_level=RiskLevel.HIGH,
        ttf_minutes=12.0,
        ttf_lower_minutes=7.0,
        ttf_upper_minutes=19.0,
        explanation="Precursor pattern 4/5 matched on R01",
        evidence=a_r01.evidence,
    )
    monkeypatch.setattr(
        oracle_agent_mod,
        "predict_failures",
        lambda dataset, source, as_of, confirmed, incidents=None: [fake_pred],
    )

    state: PipelineState = {
        "dataset": "bgl",
        "source": "toy_nonexistent",
        "window_start": BASE,
        "window_end": BASE + timedelta(minutes=15),
        "anomalies": [a_r02, a_r01],
        "confirmed": [a_r02, a_r01],
    }
    out = run_oracle(state)
    assert set(out) == {"incidents", "predictions", "evidence_graphs"}
    assert len(out["incidents"]) == 1
    assert len(out["evidence_graphs"]) == 1
    assert out["predictions"] == [fake_pred]

    eg0 = out["evidence_graphs"][0]
    assert sum(1 for n in eg0.nodes if n.is_root) == 1
    eg_node_ids = {n.node_id for n in eg0.nodes}
    assert all(e.source in eg_node_ids and e.target in eg_node_ids for e in eg0.edges)

    inc = out["incidents"][0]
    assert inc.components == ["R01", "R02"]
    assert inc.root_causes and inc.root_causes[0].component == "R01"
    assert inc.root_causes[0].evidence
    # Prediction merged into incident timeline
    assert any(ev.kind == "prediction" and ev.ref_id == fake_pred.prediction_id for ev in inc.timeline)

    # Contract serialization round-trip
    inc_file = tmp_path / "incidents.json"
    eg_file = tmp_path / "evidence_graphs.json"
    save_models(inc_file, out["incidents"])
    save_models(eg_file, out["evidence_graphs"])
    assert load_models(inc_file, CorrelatedIncident) == out["incidents"]
    assert load_models(eg_file, EvidenceGraph) == out["evidence_graphs"]


def test_run_oracle_never_raises_on_internal_error(monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("boom inside correlation")

    monkeypatch.setattr(oracle_agent_mod, "oracle_analyze", explode)
    out = run_oracle({"dataset": "bgl", "source": "sample", "confirmed": []})
    assert out["incidents"] == []
    assert out["predictions"] == []
    assert out["evidence_graphs"] == []
    assert out["errors"] == ["oracle: boom inside correlation"]


def test_graph_nodes_auto_binds_real_run_oracle_and_cli_writes_outputs(
    tmp_path, monkeypatch, capsys
):
    import logpulse.config as cfg_mod
    import logpulse.graph.nodes as nodes_mod
    from logpulse.graph import stubs

    reloaded_nodes = reload(nodes_mod)
    assert reloaded_nodes.run_oracle is not stubs.stub_run_oracle

    out_root = tmp_path / "outputs"
    proc_root = tmp_path / "processed"
    monkeypatch.setattr(cfg_mod, "OUTPUT_DIR", out_root)
    monkeypatch.setattr(cfg_mod, "PROCESSED_DIR", proc_root)
    monkeypatch.setattr(oracle_agent_mod, "output_path", cfg_mod.output_path)
    monkeypatch.setattr(oracle_agent_mod, "processed_path", cfg_mod.processed_path)

    a1 = _toy_anomaly("R01", offset_min=0, severity=Severity.CRITICAL)
    a2 = _toy_anomaly("R02", offset_min=20, severity=Severity.MEDIUM)
    t1 = TrialResult(
        anomaly_id=a1.anomaly_id,
        verdict=Verdict.CONFIRMED,
        confidence=0.9,
        real_score=0.9,
        checks=[],
        prosecution=["real"],
        defense=[],
        rationale="Confirmed",
    )
    t2 = TrialResult(
        anomaly_id=a2.anomaly_id,
        verdict=Verdict.DISMISSED,
        confidence=0.8,
        real_score=0.2,
        checks=[],
        prosecution=[],
        defense=["benign"],
        rationale="Dismissed",
    )
    save_models(cfg_mod.output_path("bgl", "sample", "anomalies.json"), [a1, a2])
    save_models(cfg_mod.output_path("bgl", "sample", "trials.json"), [t1, t2])
    save_json(
        cfg_mod.processed_path("bgl", "sample", "split.json"),
        {
            "dataset": "bgl",
            "source": "sample",
            "start": (BASE - timedelta(hours=2)).isoformat(),
            "train_end": (BASE - timedelta(hours=1)).isoformat(),
            "end": (BASE + timedelta(hours=1)).isoformat(),
        },
    )

    main(["--dataset", "bgl", "--source", "sample"])
    captured = capsys.readouterr().out
    assert "Oracle correlated 1 confirmed anomalies -> 1 incident(s)" in captured

    loaded = load_models(cfg_mod.output_path("bgl", "sample", "incidents.json"), CorrelatedIncident)
    assert len(loaded) == 1
    assert loaded[0].components == ["R01"]
    assert oracle_correlate("bgl", "sample", [a1])[0].incident_id == loaded[0].incident_id


def test_oracle_analyze_caps_llm_explanations_at_top_root_of_top_3_incidents(monkeypatch):
    """At most 3 LLM calls per run: only root_causes[0] of the top 3 incidents."""
    import logpulse.agents.oracle.root_cause as rc_mod

    monkeypatch.setenv("LOGPULSE_LLM_MODE", "live")
    calls: list[tuple[str, str]] = []

    def spy_explain(inc, root, *, anomalies=None):
        calls.append((inc.incident_id, root.component))
        return root.model_copy(update={"explanation": f"LLM: {root.explanation}"})

    monkeypatch.setattr(rc_mod, "explain_root_cause_with_llm", spy_explain)

    # Create 5 well-separated incidents (30 min apart), each with 2 components -> 10 RootCauses total
    confirmed: list[Anomaly] = []
    for k in range(5):
        base_min = k * 40
        confirmed.append(_toy_anomaly(f"R{k:02d}A", offset_min=base_min, severity=Severity.CRITICAL))
        confirmed.append(_toy_anomaly(f"R{k:02d}B", offset_min=base_min + 3, severity=Severity.MEDIUM))

    incidents, _, _ = oracle_analyze(
        "bgl",
        "toy_nonexistent",
        confirmed,
        as_of=BASE + timedelta(hours=5),
        use_llm=True,
    )
    assert len(incidents) == 5
    assert len(calls) == 3  # strictly <= 3 calls per run
    for idx, inc in enumerate(incidents):
        assert len(inc.root_causes) == 2
        if idx < 3:
            assert inc.root_causes[0].explanation.startswith("LLM: ")
            assert not inc.root_causes[1].explanation.startswith("LLM: ")
        else:
            assert not inc.root_causes[0].explanation.startswith("LLM: ")


def test_run_oracle_ranks_demo_outage_rack_first_even_when_co_starting_with_lower_numbered_rack(
    tmp_path, monkeypatch
):
    """Phase 8 demo scenario regression: R03 (z=120) co-starts with R00 (z=15) before spreading to R23."""
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "off")
    a_r00 = _toy_anomaly("R00", offset_min=0, severity=Severity.CRITICAL).model_copy(
        update={"score": 15.0}
    )
    a_r03 = _toy_anomaly("R03", offset_min=0, severity=Severity.CRITICAL).model_copy(
        update={"score": 120.0}
    )
    a_r23 = _toy_anomaly("R23", offset_min=5, severity=Severity.CRITICAL).model_copy(
        update={"score": 48.0}
    )

    out = run_oracle(
        {
            "dataset": "bgl",
            "source": "toy_demo",
            "window_start": BASE - timedelta(minutes=30),
            "window_end": BASE + timedelta(minutes=15),
            "anomalies": [a_r00, a_r03, a_r23],
            "confirmed": [a_r00, a_r03, a_r23],
        }
    )
    assert set(out) == {"incidents", "predictions", "evidence_graphs"}
    assert len(out["incidents"]) == 1 and len(out["evidence_graphs"]) == 1

    inc = out["incidents"][0]
    assert inc.root_causes[0].component == "R03"
    assert all("followed 0.0s" not in rc.explanation for rc in inc.root_causes)

    # Verify both artifacts pass contract load_models round-trip
    inc_path = tmp_path / "incidents.json"
    eg_path = tmp_path / "evidence_graphs.json"
    save_models(inc_path, out["incidents"])
    save_models(eg_path, out["evidence_graphs"])
    assert load_models(inc_path, CorrelatedIncident) == out["incidents"]
    assert load_models(eg_path, EvidenceGraph) == out["evidence_graphs"]
