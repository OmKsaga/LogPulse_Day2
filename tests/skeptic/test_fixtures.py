"""Sanity tests for the Skeptic toy fixtures: schemas and the scenario's intended properties."""
from __future__ import annotations

import pandas as pd
import pytest

from logpulse.contracts import (
    EVENT_COLUMNS,
    INCIDENT_COLUMNS,
    METRIC_COLUMNS,
    TEMPLATE_COLUMNS,
    Anomaly,
    Severity,
)

from . import fixtures as fx


@pytest.fixture(scope="module")
def metrics() -> pd.DataFrame:
    return fx.make_toy_metrics()


@pytest.fixture(scope="module")
def by_role() -> dict[str, Anomaly]:
    return fx.toy_anomalies_by_role()


def _series(metrics: pd.DataFrame, component: str, metric: str) -> pd.Series:
    m = metrics[metrics["component"] == component]
    return m.set_index("window_start")[metric]


# ---------------------------------------------------------------- schemas

def test_metrics_schema(metrics):
    assert list(metrics.columns) == METRIC_COLUMNS
    assert len(metrics) == fx.TOY_DAYS * fx.WINDOWS_PER_DAY * len(fx.TOY_COMPONENTS)
    assert set(metrics["component"]) == set(fx.TOY_COMPONENTS)
    assert str(metrics["window_start"].dt.tz) == "UTC"
    levels = metrics[list(fx.LEVEL_COUNT_COLUMNS)].sum(axis=1)
    assert (metrics["event_count"] == levels).all()
    expected_rate = (metrics["error_count"] + metrics["fatal_count"]) / metrics["event_count"]
    assert (metrics["error_rate"] - expected_rate).abs().max() < 1e-12
    assert (metrics[list(fx.LEVEL_COUNT_COLUMNS)] >= 0).all().all()


def test_metrics_are_deterministic_and_copies():
    a, b = fx.make_toy_metrics(), fx.make_toy_metrics()
    pd.testing.assert_frame_equal(a, b)
    a.loc[0, "event_count"] = -1
    assert fx.make_toy_metrics().loc[0, "event_count"] != -1


def test_too_few_days_rejected():
    with pytest.raises(ValueError):
        fx.make_toy_metrics(days=3)


def test_daily_rhythm(metrics):
    m = metrics[metrics["component"] == fx.SPIKE_COMPONENT]
    hour = m["window_start"].dt.hour
    assert m.loc[hour.between(12, 17), "event_count"].mean() > m.loc[hour.between(0, 5), "event_count"].mean() + 30


def test_incidents_schema_train_only():
    inc = fx.make_toy_incidents()
    assert list(inc.columns) == INCIDENT_COLUMNS
    assert (inc["start_ts"] < fx.toy_train_end()).all()
    assert (inc["end_ts"] > inc["start_ts"]).all()
    assert str(inc["start_ts"].dt.tz) == "UTC"


def test_templates_schema():
    t = fx.make_toy_templates()
    assert list(t.columns) == TEMPLATE_COLUMNS
    assert t["template_id"].is_unique
    for a in fx.make_toy_anomalies():
        assert set(a.template_ids) <= set(t["template_id"])


def test_events_schema_train_only():
    ev = fx.make_toy_events()
    assert list(ev.columns) == EVENT_COLUMNS
    assert (ev["timestamp"] < fx.toy_train_end()).all()
    assert str(ev["timestamp"].dt.tz) == "UTC"
    assert set(ev["template_id"]) == set(fx.TEMPLATES)
    counts = ev["template_id"].value_counts()
    assert counts.index[0] == fx.JOB_TEMPLATE  # double-hummer alignment exceptions is #1 by count


def test_split_shape():
    s = fx.make_toy_split()
    assert set(s) == {"dataset", "source", "start", "train_end", "end"}
    assert pd.Timestamp(s["start"]) < pd.Timestamp(s["train_end"]) < pd.Timestamp(s["end"])


# ---------------------------------------------------------------- anomalies

def test_anomalies_are_valid_contracts(by_role, metrics):
    assert list(by_role) == list(fx.ROLES)
    for a in by_role.values():
        Anomaly.model_validate(a.model_dump(mode="json"))  # JSON round trip
        assert a.anomaly_id == f"{a.dataset}:{a.detector.value}:{a.component}:{a.window_start:%Y%m%dT%H%M}"
        assert pd.Timestamp(a.window_start) >= fx.toy_train_end(), "anomalies live in the test period"
        observed = _series(metrics, a.component, a.metric_name).loc[pd.Timestamp(a.window_start)]
        assert a.observed == pytest.approx(float(observed))
        assert a.severity == fx.severity_for(a.score)
        assert a.score >= 3.5
        assert a.evidence and all(e.event_id.startswith("bgl:") for e in a.evidence)


def test_intended_severities(by_role):
    assert by_role["real_spike"].severity == Severity.CRITICAL
    assert by_role["daily_spike"].severity in (Severity.HIGH, Severity.CRITICAL)
    assert by_role["blip"].severity == Severity.MEDIUM


def test_real_spike_persists_and_has_train_precedents(by_role, metrics):
    a = by_role["real_spike"]
    s = _series(metrics, a.component, a.metric_name)
    median, scale = fx.robust_baseline(metrics, a.component, a.metric_name, fx.toy_train_end())
    start = pd.Timestamp(a.window_start)
    following = s.loc[start: start + (fx.SPIKE_WINDOWS - 1) * fx.WINDOW]
    assert len(following) == fx.SPIKE_WINDOWS
    assert (following > median + 3 * scale).all()

    # Train-period windows as extreme as 0.7 x score exist, and each is followed by an
    # incident within the lookback.
    train = s[s.index < fx.toy_train_end()]
    similar = train[(train - median) / scale >= 0.7 * a.score]
    assert len(similar) == fx.SPIKE_WINDOWS * len(fx.PRECEDENT_SPIKES)
    inc = fx.make_toy_incidents()
    look = pd.Timedelta(minutes=fx.LOOKBACK)
    for ts in similar.index:
        assert ((inc["start_ts"] > ts) & (inc["start_ts"] <= ts + look)).any()


def test_real_spike_is_not_seasonal(by_role, metrics):
    a = by_role["real_spike"]
    s = _series(metrics, a.component, a.metric_name)
    start = pd.Timestamp(a.window_start)
    previous = [s.loc[start - pd.Timedelta(days=d)] for d in range(1, fx.TOY_DAYS)]
    assert all(v < a.observed for v in previous)


def test_daily_spike_is_seasonal_and_persistent(by_role, metrics):
    a = by_role["daily_spike"]
    s = _series(metrics, a.component, a.metric_name)
    start = pd.Timestamp(a.window_start)
    previous = [s.loc[start - pd.Timedelta(days=d)] for d in range(1, fx.TOY_DAYS)]
    assert all(v >= a.observed for v in previous), "same time on every earlier day was at least as high"
    median, scale = fx.robust_baseline(metrics, a.component, a.metric_name, fx.toy_train_end())
    nxt = s.loc[start + fx.WINDOW: start + (fx.JOB_WINDOWS - 1) * fx.WINDOW]
    assert (nxt > median + 3 * scale).all()
    # No train incident within the lookback after any of the job runs.
    inc = fx.make_toy_incidents()
    look = pd.Timedelta(minutes=fx.LOOKBACK)
    for d in range(fx.TOY_DAYS):
        ts = fx.at(d, fx.JOB_TIME)
        assert not ((inc["start_ts"] > ts) & (inc["start_ts"] <= ts + look)).any()


def test_blip_is_single_window_and_never_seen_before(by_role, metrics):
    a = by_role["blip"]
    s = _series(metrics, a.component, a.metric_name)
    median, scale = fx.robust_baseline(metrics, a.component, a.metric_name, fx.toy_train_end())
    start = pd.Timestamp(a.window_start)
    for k in range(1, fx.BLIP_QUIET_RADIUS + 1):
        assert s.loc[start + k * fx.WINDOW] == round(median)
        assert s.loc[start - k * fx.WINDOW] == round(median)
    train = s[s.index < fx.toy_train_end()]
    assert ((train - median) / scale < 0.7 * a.score).all(), "no train precedent for the blip"
    previous = [s.loc[start - pd.Timedelta(days=d)] for d in range(1, fx.TOY_DAYS)]
    assert all(v < a.observed for v in previous)


def test_no_corroboration_between_toy_anomalies(by_role):
    """The three toy anomalies are far apart (> 15 min) unless they are on different days."""
    items = list(by_role.values())
    for i, a in enumerate(items):
        for b in items[i + 1:]:
            gap = abs(pd.Timestamp(a.window_start) - pd.Timestamp(b.window_start))
            assert gap > pd.Timedelta("15min")


def test_expected_score_arithmetic():
    """Documents the intended verdicts with the default weights from the plan."""
    w = {"seasonality": 0.20, "historical_precedent": 0.30, "persistence": 0.20,
         "corroboration": 0.15, "known_benign": 0.15}
    bonus = {"CRITICAL": 0.10, "HIGH": 0.05, "MEDIUM": 0.0, "LOW": 0.0}

    def score(real: dict[str, bool], weights: dict[str, float], sev: str) -> float:
        return min(1.0, sum(weights[k] for k, v in real.items() if v) / sum(weights.values()) + bonus[sev])

    real = score({"seasonality": True, "persistence": True, "historical_precedent": True,
                  "corroboration": False, "known_benign": True}, w, "CRITICAL")
    daily = score({"seasonality": False, "persistence": True, "historical_precedent": False,
                   "corroboration": False, "known_benign": False}, w, "HIGH")
    w_blip = {**w, "historical_precedent": 0.15}  # "never seen before" -> halved weight
    blip = score({"seasonality": True, "persistence": False, "historical_precedent": True,
                  "corroboration": False, "known_benign": True}, w_blip, "MEDIUM")
    assert real >= 0.60
    assert daily <= 0.35
    assert 0.35 < blip < 0.60
