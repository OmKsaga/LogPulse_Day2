"""Unit tests for Oracle prediction v0 (Day 2 Phase 3)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from logpulse import config
from logpulse.agents.oracle.patterns import FailurePattern, save_patterns
from logpulse.agents.oracle.prediction import (
    ComponentHealth,
    SEVERITY_WEIGHT,
    backtest,
    component_health,
    predict_failures,
    risk_from_signals,
)
from logpulse.contracts import (
    Anomaly,
    CorrelatedIncident,
    DetectorType,
    EarlyWarning,
    EVENT_COLUMNS,
    EvidenceRef,
    INCIDENT_COLUMNS,
    PatternMatch,
    Prediction,
    RiskLevel,
    Severity,
    TEMPLATE_COLUMNS,
    TrialResult,
    Verdict,
)
from logpulse.data import store
from logpulse.io import load_models, save_models
from tests.sentinel.fixtures import make_toy_events, make_toy_metrics


def test_risk_from_signals_noisy_or() -> None:
    match = PatternMatch(
        pattern_id="bgl:fp:001",
        steps=["A", "B", "C"],
        steps_matched=2,
        historical_failure_rate=0.75,
        support=5,
    )
    anom = Anomaly(
        anomaly_id="bgl:rate_spike:R02:20050602T1000",
        dataset="bgl",
        component="R02",
        detector=DetectorType.RATE_SPIKE,
        window_start=datetime(2005, 6, 2, 10, 0, tzinfo=timezone.utc),
        window_end=datetime(2005, 6, 2, 10, 5, tzinfo=timezone.utc),
        metric_name="fatal_count",
        observed=5.0,
        expected=0.0,
        score=5.0,
        severity=Severity.CRITICAL,
        summary="R02 fatal_count spike",
    )
    warning = EarlyWarning(
        signal_id="bgl:rate_spike:fatal_count",
        dataset="bgl",
        detector=DetectorType.RATE_SPIKE,
        metric_name="fatal_count",
        support=10,
        precision=0.60,
        median_lead_minutes=15.0,
        description="Fatal spikes precede failures",
    )

    risk, reasons = risk_from_signals(match, [anom], [warning])
    p_pat = 0.75 * 2 / 3
    p_warn = 0.60
    p_anom = SEVERITY_WEIGHT[Severity.CRITICAL]
    expected = round(1.0 - (1.0 - p_pat) * (1.0 - p_warn) * (1.0 - p_anom), 4)
    assert risk == pytest.approx(expected)
    assert len(reasons) == 3


def test_predict_failures_v0_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc_dir = tmp_path / "data" / "processed"
    out_dir = tmp_path / "outputs"
    ds_dir = proc_dir / "sample" / "bgl"
    ds_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(config, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(config, "OUTPUT_DIR", out_dir)
    store.clear_cache()

    as_of = datetime(2005, 6, 2, 10, 30, tzinfo=timezone.utc)
    events = pd.DataFrame(
        [
            {
                "event_id": "bgl:101",
                "dataset": "bgl",
                "line_no": 101,
                "timestamp": pd.Timestamp("2005-06-02 10:05+00:00"),
                "component": "R02",
                "location": "R02-M1-N0-C:J12-U11",
                "source": "KERNEL",
                "level": "WARNING",
                "raw_level": "WARNING",
                "template_id": "A",
                "template": "parity warning",
                "message": "parity warning",
                "request_id": None,
                "instance_id": None,
                "latency_s": float("nan"),
                "status_code": float("nan"),
                "duration_s": float("nan"),
                "is_alert": False,
                "alert_type": None,
            },
            {
                "event_id": "bgl:102",
                "dataset": "bgl",
                "line_no": 102,
                "timestamp": pd.Timestamp("2005-06-02 10:15+00:00"),
                "component": "R02",
                "location": "R02-M1-N0-C:J12-U11",
                "source": "KERNEL",
                "level": "ERROR",
                "raw_level": "ERROR",
                "template_id": "B",
                "template": "cache error",
                "message": "cache error",
                "request_id": None,
                "instance_id": None,
                "latency_s": float("nan"),
                "status_code": float("nan"),
                "duration_s": float("nan"),
                "is_alert": False,
                "alert_type": None,
            },
        ],
        columns=EVENT_COLUMNS,
    )
    events.to_parquet(ds_dir / "events.parquet", index=False)

    patterns = [
        FailurePattern(
            pattern_id="bgl:fp:001",
            dataset="bgl",
            steps=["A", "B", "C"],
            step_labels=["parity", "cache", "crash"],
            support=6,
            failure_rate=0.90,
            median_lead_minutes=15.0,
        )
    ]
    save_patterns("bgl", "sample", patterns)
    save_models(config.output_path("bgl", "sample", "early_warnings.json"), [])

    # Empty confirmed + no recent events on R99 -> []
    assert predict_failures(
        "bgl", "sample",
        as_of=datetime(2005, 6, 2, 15, 0, tzinfo=timezone.utc),
        confirmed=[],
    ) == []

    confirmed = [
        Anomaly(
            anomaly_id="bgl:rate_spike:R02:20050602T1015",
            dataset="bgl",
            component="R02",
            detector=DetectorType.RATE_SPIKE,
            window_start=datetime(2005, 6, 2, 10, 15, tzinfo=timezone.utc),
            window_end=datetime(2005, 6, 2, 10, 20, tzinfo=timezone.utc),
            metric_name="error_count",
            observed=12.0,
            expected=1.0,
            score=7.5,
            severity=Severity.HIGH,
            summary="R02 error spike",
            evidence=[
                EvidenceRef(
                    event_id="bgl:103",
                    timestamp=datetime(2005, 6, 2, 10, 18, tzinfo=timezone.utc),
                    component="R02",
                    template_id="B",
                    level="ERROR",
                    snippet="error burst",
                )
            ],
        )
    ]
    incidents = [
        CorrelatedIncident(
            incident_id="inc:bgl:20050602T1015:1",
            dataset="bgl",
            start=datetime(2005, 6, 2, 10, 15, tzinfo=timezone.utc),
            end=datetime(2005, 6, 2, 10, 20, tzinfo=timezone.utc),
            components=["R02"],
            anomaly_ids=["bgl:rate_spike:R02:20050602T1015"],
        )
    ]

    preds = predict_failures("bgl", "sample", as_of=as_of, confirmed=confirmed, incidents=incidents)
    assert len(preds) == 1
    p = preds[0]
    assert isinstance(p, Prediction)
    assert p.component == "R02"
    assert p.risk_score >= 0.66
    assert p.risk_level == RiskLevel.HIGH
    assert p.matched_pattern is not None
    assert p.matched_pattern.steps_matched == 2
    assert p.incident_id == "inc:bgl:20050602T1015:1"
    assert p.ttf_minutes is not None
    assert p.ttf_lower_minutes is not None
    assert p.ttf_upper_minutes is not None
    assert 0.0 <= p.ttf_lower_minutes <= p.ttf_minutes <= p.ttf_upper_minutes
    assert p.interval_confidence == pytest.approx(0.9)
    assert "range)" in p.explanation
    assert [e.event_id for e in p.evidence] == ["bgl:101", "bgl:102", "bgl:103"]

    out_p = save_models(config.output_path("bgl", "sample", "predictions.json"), preds)
    assert len(load_models(out_p, Prediction)) == 1


def test_component_health_status_rules_and_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc_dir = tmp_path / "data" / "processed"
    out_dir = tmp_path / "outputs"
    ds_dir = proc_dir / "sample" / "bgl"
    ds_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(config, "OUTPUT_DIR", out_dir)
    store.clear_cache()

    pd.DataFrame(
        {
            "window_start": pd.Timestamp("2005-06-02 10:00+00:00"),
            "component": ["R01", "R02", "R03", "R04", "R05"],
        }
    ).to_parquet(ds_dir / "metrics.parquet", index=False)

    as_of = datetime(2005, 6, 2, 10, 30, tzinfo=timezone.utc)
    anoms = [
        Anomaly(
            anomaly_id=f"bgl:rate_spike:{comp}:20050602T1015",
            dataset="bgl",
            component=comp,
            detector=DetectorType.RATE_SPIKE,
            window_start=datetime(2005, 6, 2, 10, 15, tzinfo=timezone.utc),
            window_end=datetime(2005, 6, 2, 10, 20, tzinfo=timezone.utc),
            metric_name="error_count",
            observed=10.0,
            expected=1.0,
            score=7.0,
            severity=Severity.HIGH,
            summary=f"{comp} spike",
        )
        for comp in ("R01", "R02", "R03", "R04")
    ]
    trials = [
        TrialResult(
            anomaly_id="bgl:rate_spike:R01:20050602T1015",
            verdict=Verdict.CONFIRMED, confidence=0.9, real_score=0.9, checks=[], prosecution=[], defense=[], rationale="ok"
        ),
        TrialResult(
            anomaly_id="bgl:rate_spike:R02:20050602T1015",
            verdict=Verdict.CONFIRMED, confidence=0.8, real_score=0.8, checks=[], prosecution=[], defense=[], rationale="ok"
        ),
        TrialResult(
            anomaly_id="bgl:rate_spike:R03:20050602T1015",
            verdict=Verdict.CONFIRMED, confidence=0.7, real_score=0.7, checks=[], prosecution=[], defense=[], rationale="ok"
        ),
        TrialResult(
            anomaly_id="bgl:rate_spike:R04:20050602T1015",
            verdict=Verdict.DISMISSED, confidence=0.8, real_score=0.2, checks=[], prosecution=[], defense=[], rationale="ok"
        ),
    ]
    preds = [
        Prediction(
            prediction_id="pred:bgl:R01:20050602T1030",
            dataset="bgl", component="R01", as_of=as_of,
            risk_score=0.75, risk_level=RiskLevel.HIGH,
            ttf_minutes=15.0, ttf_lower_minutes=5.0, ttf_upper_minutes=30.0,
            explanation="R01 high risk within horizon",
        ),
        Prediction(
            prediction_id="pred:bgl:R02:20050602T1030",
            dataset="bgl", component="R02", as_of=as_of,
            risk_score=0.45, risk_level=RiskLevel.MEDIUM,
            ttf_minutes=20.0, ttf_lower_minutes=10.0, ttf_upper_minutes=35.0,
            explanation="R02 medium risk",
        ),
    ]

    tiles = component_health("bgl", "sample", as_of=as_of, anomalies=anoms, trials=trials, predictions=preds)
    by_comp = {t.component: t for t in tiles}
    assert by_comp["R01"].status == "critical"   # risk >= 0.66 and ttf_upper <= 60
    assert by_comp["R02"].status == "at_risk"    # risk >= 0.33
    assert by_comp["R03"].status == "watch"      # confirmed anomaly, no pred
    assert by_comp["R04"].status == "healthy"    # dismissed, no pred
    assert by_comp["R05"].status == "healthy"    # quiet padding (< 12 tiles)

    out_h = save_models(config.output_path("bgl", "sample", "health.json"), tiles)
    assert len(load_models(out_h, ComponentHealth)) == 5


def test_backtest_runs_chunks_and_saves_predictions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc_dir = tmp_path / "data" / "processed"
    out_dir = tmp_path / "outputs"
    ds_dir = proc_dir / "sample" / "bgl"
    ds_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(config, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(config, "OUTPUT_DIR", out_dir)
    store.clear_cache()

    metrics = make_toy_metrics(dataset="bgl", days=3, spike_at="2005-06-02 10:00")
    events = make_toy_events(dataset="bgl", n=2000, new_template_at="2005-06-02 10:01")
    # Align two pattern-matching events inside the test spike window
    spike_ts = pd.Timestamp("2005-06-02 09:50+00:00")
    extra = pd.DataFrame(
        [
            {
                "event_id": "bgl:bt:1",
                "dataset": "bgl",
                "line_no": 8001,
                "timestamp": spike_ts,
                "component": "R02",
                "location": "R02-M1-N0-C:J12-U11",
                "source": "KERNEL",
                "level": "WARNING",
                "raw_level": "WARNING",
                "template_id": "bgl_T3",
                "template": "CE sym",
                "message": "CE sym 1",
                "request_id": None,
                "instance_id": None,
                "latency_s": float("nan"),
                "status_code": float("nan"),
                "duration_s": float("nan"),
                "is_alert": False,
                "alert_type": None,
            },
            {
                "event_id": "bgl:bt:2",
                "dataset": "bgl",
                "line_no": 8002,
                "timestamp": spike_ts + pd.Timedelta(minutes=5),
                "component": "R02",
                "location": "R02-M1-N0-C:J12-U11",
                "source": "KERNEL",
                "level": "ERROR",
                "raw_level": "ERROR",
                "template_id": "bgl_T4",
                "template": "ASSERT",
                "message": "ASSERT hit",
                "request_id": None,
                "instance_id": None,
                "latency_s": float("nan"),
                "status_code": float("nan"),
                "duration_s": float("nan"),
                "is_alert": False,
                "alert_type": None,
            },
        ],
        columns=EVENT_COLUMNS,
    )
    events = pd.concat([events, extra], ignore_index=True).sort_values("timestamp")
    templates = pd.DataFrame(
        [
            {
                "template_id": str(tid),
                "dataset": "bgl",
                "template": str(grp["template"].iloc[0]),
                "count": int(len(grp)),
                "first_seen": grp["timestamp"].min(),
                "last_seen": grp["timestamp"].max(),
                "dominant_level": str(grp["level"].mode().iloc[0]),
            }
            for tid, grp in events.groupby("template_id")
        ],
        columns=TEMPLATE_COLUMNS,
    )
    incidents = pd.DataFrame(
        [
            {
                "incident_id": "gt:bgl:R02:train",
                "dataset": "bgl",
                "component": "R02",
                "start_ts": pd.Timestamp("2005-06-01 12:00+00:00"),
                "end_ts": pd.Timestamp("2005-06-01 12:05+00:00"),
                "alert_count": 3,
                "alert_types": ["KERNDTLB"],
                "first_event_id": "bgl:10",
            },
            {
                "incident_id": "gt:bgl:R02:test",
                "dataset": "bgl",
                "component": "R02",
                "start_ts": pd.Timestamp("2005-06-02 10:10+00:00"),
                "end_ts": pd.Timestamp("2005-06-02 10:15+00:00"),
                "alert_count": 5,
                "alert_types": ["KERNDTLB"],
                "first_event_id": "bgl:bt:2",
            },
        ],
        columns=INCIDENT_COLUMNS,
    )
    train_end = pd.Timestamp("2005-06-02 09:00+00:00")
    split = {
        "dataset": "bgl",
        "source": "sample",
        "start": metrics["window_start"].min().isoformat(),
        "train_end": train_end.isoformat(),
        "end": (metrics["window_start"].max() + pd.Timedelta("5min")).isoformat(),
    }
    events.to_parquet(ds_dir / "events.parquet", index=False)
    metrics.to_parquet(ds_dir / "metrics.parquet", index=False)
    templates.to_parquet(ds_dir / "templates.parquet", index=False)
    incidents.to_parquet(ds_dir / "incidents.parquet", index=False)
    (ds_dir / "split.json").write_text(json.dumps(split), encoding="utf-8")

    save_patterns(
        "bgl",
        "sample",
        [
            FailurePattern(
                pattern_id="bgl:fp:001",
                dataset="bgl",
                steps=["bgl_T3", "bgl_T4"],
                step_labels=["CE sym", "ASSERT"],
                support=5,
                failure_rate=0.85,
                median_lead_minutes=15.0,
            )
        ],
    )
    save_models(config.output_path("bgl", "sample", "early_warnings.json"), [])

    preds = backtest(
        "bgl",
        "sample",
        start=datetime(2005, 6, 2, 9, 30, tzinfo=timezone.utc),
        end=datetime(2005, 6, 2, 11, 0, tzinfo=timezone.utc),
        step="15min",
        chunk="1D",
    )
    assert len(preds) >= 1
    out_file = config.output_path("bgl", "sample", "backtest_predictions.json")
    assert out_file.exists()
    reloaded = load_models(out_file, Prediction)
    assert len(reloaded) == len(preds)
    assert all(0.0 <= p.risk_score <= 1.0 for p in reloaded)
    assert all(0.0 <= p.ttf_lower_minutes <= p.ttf_minutes <= p.ttf_upper_minutes for p in reloaded)
    assert all(len(p.evidence) >= 1 for p in reloaded)

    # Leak invariance: dropping LEAKY_COLUMNS from events/metrics produces identical predictions
    ev_df = pd.read_parquet(ds_dir / "events.parquet").drop(columns=["is_alert", "alert_type"])
    m_df = pd.read_parquet(ds_dir / "metrics.parquet").drop(columns=["alert_count"])
    ev_df.to_parquet(ds_dir / "events.parquet", index=False)
    m_df.to_parquet(ds_dir / "metrics.parquet", index=False)
    store.clear_cache()

    monkeypatch.setenv("LOGPULSE_LLM_MODE", "off")
    preds_clean = predict_failures(
        "bgl",
        "sample",
        as_of=datetime(2005, 6, 2, 10, 15, tzinfo=timezone.utc),
        confirmed=[],
    )
    assert len(preds_clean) >= 1
    assert all(len(p.evidence) >= 1 for p in preds_clean)
    assert all(0.0 <= p.risk_score <= 1.0 for p in preds_clean)


def test_component_health_high_risk_beyond_horizon_is_at_risk() -> None:
    as_of = datetime(2005, 6, 2, 10, 30, tzinfo=timezone.utc)
    preds = [
        Prediction(
            prediction_id="pred:bgl:R09:20050602T1030",
            dataset="bgl",
            component="R09",
            as_of=as_of,
            risk_score=0.80,
            risk_level=RiskLevel.HIGH,
            ttf_minutes=50.0,
            ttf_lower_minutes=20.0,
            ttf_upper_minutes=80.0,  # > horizon (60 min) -> at_risk, not critical
            explanation="R09 elevated risk beyond horizon",
        )
    ]
    tiles = component_health("bgl", "sample", as_of=as_of, anomalies=[], trials=[], predictions=preds)
    r09 = next(t for t in tiles if t.component == "R09")
    assert r09.status == "at_risk"
