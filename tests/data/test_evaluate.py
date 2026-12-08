"""evaluate.py and replay.select_demo_incident on toy, hand-computed data."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from logpulse import config
from logpulse.contracts import (Anomaly, CheckResult, DetectorType, Prediction, RiskLevel, Severity, TrialResult,
                                Verdict)
from logpulse.data import evaluate, replay, store
from logpulse.io import save_models

T0 = datetime(2005, 11, 27, 12, 0, tzinfo=timezone.utc)


def at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def incidents(rows: list[tuple[str, float, int]]) -> pd.DataFrame:
    """rows: (component, start minute, alert_count); each incident lasts 2 minutes."""
    return pd.DataFrame([{
        "incident_id": f"gt:bgl:{c}:{i}", "dataset": "bgl", "component": c, "start_ts": pd.Timestamp(at(m)),
        "end_ts": pd.Timestamp(at(m + 2)), "alert_count": n, "alert_types": ["KERNDTLB"], "first_event_id": f"bgl:{i}",
    } for i, (c, m, n) in enumerate(rows)])


def pred(component: str, minute: float, level: RiskLevel = RiskLevel.HIGH, lo: float | None = None,
         hi: float | None = None) -> Prediction:
    return Prediction(prediction_id=f"pred:bgl:{component}:{minute}", dataset="bgl", component=component,
                      as_of=at(minute), risk_score={"HIGH": 0.8, "MEDIUM": 0.5, "LOW": 0.1}[level.value],
                      risk_level=level, ttf_lower_minutes=lo, ttf_upper_minutes=hi, explanation="test")


def anomaly(component: str, minute: float, i: int = 0) -> Anomaly:
    return Anomaly(anomaly_id=f"bgl:rate_spike:{component}:{minute}:{i}", dataset="bgl", component=component,
                   detector=DetectorType.RATE_SPIKE,
                   window_start=at(minute), window_end=at(minute + 5), metric_name="event_count", observed=50,
                   expected=5, score=9.0, severity=Severity.HIGH, summary="spike")


def trial(a: Anomaly, verdict: Verdict) -> TrialResult:
    return TrialResult(anomaly_id=a.anomaly_id, verdict=verdict, confidence=0.8, real_score=0.5,
                       checks=[CheckResult(name="persistence", points_to_real=True, weight=1.0, detail="x")],
                       prosecution=[], defense=[], rationale="r")


# ---------- evaluate_predictions ----------

def test_precision_recall_and_lead():
    inc = incidents([("R03", 30, 10), ("R05", 100, 5)])
    preds = [pred("R03", 0), pred("R03", 20), pred("R07", 10)]    # 2 hits on R03, 1 miss on R07
    m = evaluate.evaluate_predictions(preds, inc, horizon_minutes=60)
    assert m["n_predictions"] == 3 and m["true_positives"] == 2
    assert m["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["recall"] == m["warned_share"] == 0.5                  # R03 warned, R05 not
    assert m["lead_minutes"] == [30.0]                               # earliest hitting as_of: minute 0
    assert m["median_lead_minutes"] == 30.0


def test_wrong_component_and_outside_horizon_are_not_hits():
    inc = incidents([("R03", 90, 10)])
    m = evaluate.evaluate_predictions([pred("R04", 80), pred("R03", 0)], inc, horizon_minutes=60)
    assert m["true_positives"] == 0 and m["recall"] == 0.0 and m["median_lead_minutes"] is None


def test_prediction_after_start_is_not_a_hit():
    inc = incidents([("R03", 30, 10)])
    assert evaluate.evaluate_predictions([pred("R03", 30)], inc, 60)["true_positives"] == 0   # (as_of, as_of+h]


def test_min_level_filters_low_risk():
    inc = incidents([("R03", 30, 10)])
    m = evaluate.evaluate_predictions([pred("R03", 0, RiskLevel.LOW)], inc, 60)
    assert m["n_predictions"] == 0 and m["precision"] == 0.0


# ---------- evaluate_intervals ----------

def test_interval_coverage():
    inc = incidents([("R03", 30, 10)])
    inside = [pred("R03", 0, lo=20, hi=40), pred("R03", 10, lo=10, hi=25)]        # leads 30 and 20
    assert evaluate.evaluate_intervals(inside, inc, 60) == {"coverage": 1.0, "n": 2}
    mixed = inside + [pred("R03", 20, lo=0, hi=5)]                                  # lead 10, outside
    assert evaluate.evaluate_intervals(mixed, inc, 60)["coverage"] == pytest.approx(2 / 3, abs=1e-4)
    assert evaluate.evaluate_intervals([pred("R03", 0)], inc, 60) == {"coverage": None, "n": 0}


# ---------- evaluate_trials ----------

def test_false_alarm_reduction():
    inc = incidents([("R03", 30, 10)])
    real = anomaly("R03", 0)                      # incident starts 30 min after window_start -> real
    fa1, fa2 = anomaly("R09", 0, 1), anomaly("R09", 200, 2)
    trials = [trial(real, Verdict.CONFIRMED), trial(fa1, Verdict.DISMISSED), trial(fa2, Verdict.CONFIRMED)]
    m = evaluate.evaluate_trials(trials, [real, fa1, fa2], inc, lookback_minutes=60)
    assert m == {"sentinel_only_false_alarms": 2, "after_skeptic_false_alarms": 1, "false_alarm_reduction": 0.5,
                 "real_dismissed": 0, "real_alerts": 1, "total": 3}


def test_dismissing_a_real_alert_is_counted():
    inc = incidents([("R03", 2, 10)])             # overlaps the anomaly window
    a = anomaly("R03", 0)
    m = evaluate.evaluate_trials([trial(a, Verdict.DISMISSED)], [a], inc, 60)
    assert m["real_dismissed"] == 1 and m["sentinel_only_false_alarms"] == 0 and m["false_alarm_reduction"] == 0.0


# ---------- select_demo_incident ----------

@pytest.fixture
def toy_store(tmp_path, monkeypatch):
    """Ground truth: R03 incident with a confirmed precursor 30 min before; a bigger R05 incident without one;
    a bigger R07 incident with a precursor but another R07 incident 20 min earlier (not quiet)."""
    inc = incidents([("R03", 120, 10), ("R05", 150, 40), ("R07", 100, 30), ("R07", 120, 35), ("R01", -500, 99)])
    monkeypatch.setattr(store, "load_incidents", lambda ds, src="sample": inc)
    monkeypatch.setattr(store, "load_split", lambda ds, src="sample": {"train_end": at(0).isoformat()})
    monkeypatch.setattr(store, "load_events", lambda *a, **k: pd.DataFrame({"template_id": []}))
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    pre_r03, pre_r07 = anomaly("R03", 90), anomaly("R07", 90)
    out = tmp_path / "sample" / "bgl"
    save_models(out / "anomalies.json", [pre_r03, pre_r07, anomaly("R05", 0)])
    save_models(out / "trials.json", [trial(pre_r03, Verdict.CONFIRMED), trial(pre_r07, Verdict.CONFIRMED)])
    return out


def test_selects_quiet_incident_with_precursor(toy_store):
    scen = replay.select_demo_incident("bgl", "sample", minutes_before=60)
    assert scen.component == "R03" and scen.incident_id == "gt:bgl:R03:0"
    assert scen.replay_start == at(60) and scen.replay_end == at(130)
    assert "1 confirmed anomaly" in scen.reason
    assert (toy_store / "demo_scenario.json").exists()


def test_train_period_incidents_are_never_chosen(toy_store):
    assert replay.select_demo_incident("bgl", "sample").component != "R01"


def test_fallback_without_precursor(toy_store):
    (toy_store / "trials.json").unlink()            # nothing CONFIRMED
    scen = replay.select_demo_incident("bgl", "sample", write=False)
    assert "No test-period incident had a confirmed precursor" in scen.reason
    assert scen.component in {"R05", "R03"}           # a quiet incident inside the analysed span, largest first
