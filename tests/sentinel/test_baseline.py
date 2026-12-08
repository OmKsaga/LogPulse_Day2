"""Unit tests for Sentinel Baseline (Phase 2)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from logpulse.agents.sentinel.baseline import (
    Baseline,
    expected,
    fit_baseline,
    load_baseline,
    robust_z,
    save_baseline,
)
from logpulse.contracts import TEMPLATE_COLUMNS
from tests.sentinel.fixtures import make_toy_metrics


@pytest.mark.parametrize("dataset", ["bgl", "openstack"])
def test_baseline_spike_vs_normal_busy_hour(dataset: str) -> None:
    df = make_toy_metrics(dataset=dataset, days=3, spike_at="2005-06-02 10:00")
    train_end = datetime(2005, 6, 2, 9, 0, tzinfo=timezone.utc)
    baseline = fit_baseline(df, train_end=train_end)

    comp = "R02" if dataset == "bgl" else "nova-compute"
    spike_ts = pd.Timestamp("2005-06-02 10:00", tz="UTC")
    busy_ts = pd.Timestamp("2005-06-02 14:00", tz="UTC")

    spike_row = df[(df["component"] == comp) & (df["window_start"] == spike_ts)].iloc[0]
    busy_row = df[(df["component"] == comp) & (df["window_start"] == busy_ts)].iloc[0]

    exp_spike_med, exp_spike_mad = expected(baseline, comp, "event_count", spike_ts.to_pydatetime())
    exp_busy_med, exp_busy_mad = expected(baseline, comp, "event_count", busy_ts.to_pydatetime())

    assert robust_z(float(spike_row["event_count"]), exp_spike_med, exp_spike_mad) > 5.0
    assert robust_z(float(busy_row["event_count"]), exp_busy_med, exp_busy_mad) < 3.0

    # Also check error_count spike z > 5
    err_med, err_mad = expected(baseline, comp, "error_count", spike_ts.to_pydatetime())
    assert robust_z(float(spike_row["error_count"]), err_med, err_mad) > 5.0


def test_hour_fallback_and_known_templates() -> None:
    # Build tiny metrics where hour 14 only has 3 rows (< 5) so it must fall back to global_stats
    rows = []
    for i in range(10):
        rows.append(
            {
                "window_start": pd.Timestamp("2005-06-01 10:00", tz="UTC") + pd.Timedelta(minutes=5 * i),
                "dataset": "bgl",
                "component": "R02",
                "event_count": 20,
                "error_count": 1,
                "fatal_count": 0,
                "error_rate": 0.05,
                "corrected_error_count": 0,
                "latency_p95_s": float("nan"),
                "duration_p95_s": float("nan"),
                "http_5xx_count": 0,
                "new_template_count": 0,
            }
        )
    for i in range(3):
        rows.append(
            {
                "window_start": pd.Timestamp("2005-06-01 14:00", tz="UTC") + pd.Timedelta(minutes=5 * i),
                "dataset": "bgl",
                "component": "R02",
                "event_count": 100,
                "error_count": 5,
                "fatal_count": 0,
                "error_rate": 0.05,
                "corrected_error_count": 0,
                "latency_p95_s": float("nan"),
                "duration_p95_s": float("nan"),
                "http_5xx_count": 0,
                "new_template_count": 0,
            }
        )
    df = pd.DataFrame(rows)
    train_end = datetime(2005, 6, 2, 0, 0, tzinfo=timezone.utc)

    templates = pd.DataFrame(
        [
            ["bgl_T1", "bgl", "msg 1", 10, pd.Timestamp("2005-06-01 10:00", tz="UTC"), pd.Timestamp("2005-06-01 12:00", tz="UTC"), "INFO"],
            ["bgl_T99", "bgl", "msg 99", 1, pd.Timestamp("2005-06-02 01:00", tz="UTC"), pd.Timestamp("2005-06-02 01:00", tz="UTC"), "FATAL"],
        ],
        columns=TEMPLATE_COLUMNS,
    )

    b = fit_baseline(df, train_end=train_end, templates=templates)

    assert ("R02", "event_count", 10) in b.stats
    assert ("R02", "event_count", 14) not in b.stats
    # Hour 14 falls back to global median (which is 20 since 10 of 13 rows are 20)
    assert expected(b, "R02", "event_count", datetime(2005, 6, 2, 14, 0, tzinfo=timezone.utc)) == b.global_stats[("R02", "event_count")]
    assert b.known_templates == {"bgl_T1"}


def test_save_and_load_baseline(tmp_path: Path) -> None:
    df = make_toy_metrics(dataset="bgl", days=2, spike_at=None)
    b = fit_baseline(df, train_end=datetime(2005, 6, 2, 0, 0, tzinfo=timezone.utc))
    pkl_path = tmp_path / "baseline.pkl"
    save_baseline(b, pkl_path)
    loaded = load_baseline(pkl_path)

    assert isinstance(loaded, Baseline)
    assert loaded.dataset == b.dataset
    assert loaded.train_end == b.train_end
    assert loaded.stats == b.stats
    assert loaded.global_stats == b.global_stats


def test_baseline_ignores_alert_count() -> None:
    df = make_toy_metrics(dataset="bgl", days=2)
    train_end = datetime(2005, 6, 2, 0, 0, tzinfo=timezone.utc)
    b1 = fit_baseline(df, train_end=train_end)
    b2 = fit_baseline(df.drop(columns=["alert_count"]), train_end=train_end)
    assert b1.stats == b2.stats
    assert b1.global_stats == b2.global_stats
