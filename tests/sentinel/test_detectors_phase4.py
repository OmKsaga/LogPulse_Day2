"""Unit tests for Phase 4 detectors: NEW_TEMPLATE, CORRECTED_ERROR_TREND, LATENCY_SPIKE."""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from logpulse.agents.sentinel.baseline import Baseline, fit_baseline
from logpulse.agents.sentinel.detectors import (
    detect_corrected_error_trend,
    detect_latency_spikes,
    detect_new_templates,
)
from logpulse.contracts import DetectorType, Severity
from tests.sentinel.fixtures import make_toy_events, make_toy_metrics


@pytest.mark.parametrize("dataset", ["bgl", "openstack"])
def test_detect_new_templates_on_toy_events(dataset: str) -> None:
    new_ts = "2005-06-03 18:00" if dataset == "bgl" else "2017-05-17 18:00"
    events = make_toy_events(dataset=dataset, n=2000, new_template_at=new_ts)

    train_end = datetime(2005, 6, 3, 0, 0, tzinfo=timezone.utc) if dataset == "bgl" else datetime(2017, 5, 17, 0, 0, tzinfo=timezone.utc)
    known = {f"{dataset}_T1", f"{dataset}_T2", f"{dataset}_T3", f"{dataset}_T4"}
    baseline = Baseline(dataset=dataset, train_end=train_end, known_templates=known)

    test_events = events[events["timestamp"] >= pd.Timestamp(train_end)]
    anomalies = detect_new_templates(test_events, baseline)

    assert len(anomalies) == 1
    anom = anomalies[0]
    assert anom.detector == DetectorType.NEW_TEMPLATE
    assert anom.template_ids == [f"{dataset}_T99"]
    assert anom.score == 6.0
    assert anom.severity == Severity.HIGH

    # Leak check: dropping is_alert and alert_type yields identical results
    assert detect_new_templates(test_events.drop(columns=["is_alert", "alert_type"]), baseline) == anomalies


def test_detect_new_templates_info_score_is_four() -> None:
    baseline = Baseline(
        dataset="bgl",
        train_end=datetime(2005, 6, 2, 0, 0, tzinfo=timezone.utc),
        known_templates={"bgl_T1"},
    )
    events = pd.DataFrame(
        [
            {
                "event_id": "bgl:999",
                "dataset": "bgl",
                "timestamp": pd.Timestamp("2005-06-02 05:03", tz="UTC"),
                "component": "R02",
                "level": "INFO",
                "template_id": "bgl_T50",
            }
        ]
    )
    anomalies = detect_new_templates(events, baseline)
    assert len(anomalies) == 1
    assert anomalies[0].score == 4.0
    assert anomalies[0].severity == Severity.MEDIUM


def test_detect_corrected_error_trend() -> None:
    df = make_toy_metrics(dataset="bgl", days=3, spike_at=None)
    train_end = datetime(2005, 6, 2, 9, 0, tzinfo=timezone.utc)
    baseline = fit_baseline(df, train_end=train_end)

    scan = df[df["window_start"] >= pd.Timestamp(train_end)].copy()
    # Inject a 4-window climbing trend on R02 starting at 2005-06-02 12:00
    trend_times = [
        pd.Timestamp("2005-06-02 12:00", tz="UTC") + pd.Timedelta(minutes=5 * i)
        for i in range(4)
    ]
    for ts, val in zip(trend_times, [6, 9, 12, 16]):
        mask = (scan["component"] == "R02") & (scan["window_start"] == ts)
        scan.loc[mask, "corrected_error_count"] = val

    # Also inject a 2-window blip on R04 (< min_windows=3) which must NOT trigger
    for ts, val in zip(trend_times[:2], [10, 12]):
        mask = (scan["component"] == "R04") & (scan["window_start"] == ts)
        scan.loc[mask, "corrected_error_count"] = val

    anomalies = detect_corrected_error_trend(scan, baseline, min_windows=3)
    assert len(anomalies) == 1
    anom = anomalies[0]
    assert anom.detector == DetectorType.CORRECTED_ERROR_TREND
    assert anom.component == "R02"
    assert anom.window_start == trend_times[0].to_pydatetime()
    assert anom.window_end == (trend_times[-1] + pd.Timedelta("5min")).to_pydatetime()
    assert anom.observed == 16.0
    assert anom.score >= 5.0

    # OpenStack metrics should produce no corrected error trends
    os_df = make_toy_metrics(dataset="openstack", days=2, spike_at=None)
    assert detect_corrected_error_trend(os_df, baseline) == []


def test_detect_latency_spikes_and_http_5xx() -> None:
    df = make_toy_metrics(dataset="openstack", days=3, spike_at="2005-06-02 10:00")
    train_end = datetime(2005, 6, 2, 9, 0, tzinfo=timezone.utc)
    baseline = fit_baseline(df, train_end=train_end)
    scan = df[df["window_start"] >= pd.Timestamp(train_end)].copy()

    anomalies = detect_latency_spikes(scan, baseline)
    assert len(anomalies) == 1
    assert anomalies[0].detector == DetectorType.LATENCY_SPIKE
    assert anomalies[0].window_start == datetime(2005, 6, 2, 10, 0, tzinfo=timezone.utc)
    assert anomalies[0].severity == Severity.CRITICAL

    # Even a single http_5xx_count > 0 when baseline median is 0 must fire
    single_5xx = pd.DataFrame(
        [
            {
                "window_start": pd.Timestamp("2005-06-02 15:00", tz="UTC"),
                "dataset": "openstack",
                "component": "nova-api",
                "latency_p95_s": 0.25,
                "duration_p95_s": 14.0,
                "http_5xx_count": 1,
            }
        ]
    )
    five_xx_anoms = detect_latency_spikes(single_5xx, baseline)
    assert len(five_xx_anoms) == 1
    assert five_xx_anoms[0].metric_name == "http_5xx_count"
    assert five_xx_anoms[0].score >= 3.5

    # BGL metrics should produce no latency spikes
    bgl_df = make_toy_metrics(dataset="bgl", days=2, spike_at=None)
    assert detect_latency_spikes(bgl_df, baseline) == []
