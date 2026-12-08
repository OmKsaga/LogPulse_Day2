"""Unit tests for TTF feature engineering and training set (Day 2 Phase 4)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from logpulse import config
from logpulse.agents.oracle.forecast import (
    FEATURE_NAMES,
    TTFModel,
    build_features,
    build_training_set,
    fit_ttf_model,
    load_ttf_model,
    predict_ttf,
    save_ttf_model,
)
from logpulse.agents.oracle.patterns import FailurePattern, save_patterns
from logpulse.agents.sentinel.baseline import fit_baseline
from logpulse.contracts import INCIDENT_COLUMNS, LEAKY_COLUMNS, PatternMatch, TEMPLATE_COLUMNS
from logpulse.data import store
from logpulse.io import save_models
from tests.sentinel.fixtures import make_toy_events, make_toy_metrics


def test_build_features_keys_slope_and_no_leakage() -> None:
    metrics = make_toy_metrics(dataset="bgl", days=2, spike_at=None)
    train_end = datetime(2005, 6, 1, 18, 0, tzinfo=timezone.utc)
    baseline = fit_baseline(metrics, train_end=train_end)

    as_of = datetime(2005, 6, 2, 10, 30, tzinfo=timezone.utc)
    # Inject a rising corrected-error sequence on R02 in the last 3 windows before as_of
    for idx, mins_ago in enumerate([20, 15, 10]):
        w_ts = pd.Timestamp(as_of) - pd.Timedelta(minutes=mins_ago)
        metrics.loc[(metrics["component"] == "R02") & (metrics["window_start"] == w_ts), "corrected_error_count"] = 2 + 4 * idx

    pattern = FailurePattern(
        pattern_id="bgl:fp:001",
        dataset="bgl",
        steps=["A", "B", "C"],
        step_labels=["a", "b", "c"],
        support=4,
        failure_rate=0.8,
        median_lead_minutes=18.0,
    )
    match = PatternMatch(
        pattern_id="bgl:fp:001",
        steps=["A", "B", "C"],
        steps_matched=2,
        historical_failure_rate=0.8,
        support=4,
    )

    feats = build_features("R02", as_of, metrics, match, pattern, active_warnings=2, baseline=baseline)
    assert tuple(feats.keys()) == FEATURE_NAMES
    assert all(isinstance(v, float) and np.isfinite(v) for v in feats.values())
    assert feats["pattern_steps_matched"] == 2.0
    assert feats["pattern_progress"] == pytest.approx(2.0 / 3.0)
    assert feats["corrected_error_slope"] > 0.0
    assert feats["latency_p95_s"] == 0.0  # NaN -> 0 for BGL
    assert feats["active_warning_count"] == 2.0

    # Leak check: dropping alert_count gives identical features
    clean_metrics = metrics.drop(columns=[c for c in LEAKY_COLUMNS if c in metrics.columns])
    feats_clean = build_features("R02", as_of, clean_metrics, match, pattern, active_warnings=2, baseline=baseline)
    assert feats_clean == feats


def test_build_training_set_targets_in_lookback_and_time_ordered(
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
    events = make_toy_events(dataset="bgl", n=2000)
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
    train_end = pd.Timestamp("2005-06-02 18:00", tz="UTC")
    incidents = pd.DataFrame(
        [
            {
                "incident_id": "gt:bgl:R02:train1",
                "dataset": "bgl",
                "component": "R02",
                "start_ts": pd.Timestamp("2005-06-01 15:00", tz="UTC"),
                "end_ts": pd.Timestamp("2005-06-01 15:05", tz="UTC"),
                "alert_count": 3,
                "alert_types": ["KERNDTLB"],
                "first_event_id": "bgl:10",
            },
            {
                "incident_id": "gt:bgl:R02:train2",
                "dataset": "bgl",
                "component": "R02",
                "start_ts": pd.Timestamp("2005-06-02 10:15", tz="UTC"),
                "end_ts": pd.Timestamp("2005-06-02 10:20", tz="UTC"),
                "alert_count": 5,
                "alert_types": ["KERNDTLB"],
                "first_event_id": "bgl:20",
            },
            {
                "incident_id": "gt:bgl:R02:test_excluded",
                "dataset": "bgl",
                "component": "R02",
                "start_ts": pd.Timestamp("2005-06-03 10:00", tz="UTC"),
                "end_ts": pd.Timestamp("2005-06-03 10:05", tz="UTC"),
                "alert_count": 5,
                "alert_types": ["KERNDTLB"],
                "first_event_id": "bgl:30",
            },
        ],
        columns=INCIDENT_COLUMNS,
    )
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

    save_patterns("bgl", "sample", [])
    save_models(config.output_path("bgl", "sample", "early_warnings.json"), [])

    X, y, t = build_training_set("bgl", "sample")
    assert list(X.columns) == list(FEATURE_NAMES)
    assert len(X) == len(y) == len(t) > 0
    assert (y > 0.0).all() and (y <= 60.0).all()
    assert t.is_monotonic_increasing
    assert (t < train_end).all()


def test_fit_predict_ttf_conformal_coverage_and_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(7)
    n = 200
    x = rng.uniform(0.0, 5.0, size=n)
    y = np.maximum(1.0, 30.0 - 5.0 * x + rng.normal(0.0, 2.0, size=n))
    X = pd.DataFrame({"x": x})
    times = pd.Series(pd.date_range("2005-06-01", periods=n, freq="5min", tz="UTC"))

    model = fit_ttf_model(X.iloc[:150], y[:150], alpha=0.1, times=times.iloc[:150])
    assert isinstance(model, TTFModel)
    assert model.fallback_quantiles is None
    assert model.n_train == 150

    hits = 0
    for i in range(150, n):
        pt, lo, hi = predict_ttf(model, {"x": float(x[i])})
        assert 0.0 <= lo <= pt <= hi
        if lo <= y[i] <= hi:
            hits += 1
    held_out_cov = hits / (n - 150)
    assert 0.8 <= held_out_cov <= 1.0

    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "outputs")
    save_ttf_model("bgl", "sample", model)
    loaded = load_ttf_model("bgl", "sample")
    assert loaded is not None
    assert loaded.q_hat == pytest.approx(model.q_hat)
    assert predict_ttf(loaded, {"x": 2.0}) == predict_ttf(model, {"x": 2.0})


def test_fit_ttf_model_small_sample_fallback() -> None:
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]})
    y = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0])
    model = fit_ttf_model(X, y)
    assert model.fallback_quantiles is not None
    pt, lo, hi = predict_ttf(model, {"x": 3.0})
    assert 0.0 <= lo <= pt <= hi
