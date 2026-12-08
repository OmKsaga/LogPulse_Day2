"""Unit tests for Phase 3 detectors: RATE_SPIKE and ERROR_BURST."""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from logpulse.agents.sentinel.baseline import fit_baseline
from logpulse.agents.sentinel.detectors import (
    detect_rate_spikes,
    make_anomaly_id,
    score_to_severity,
)
from logpulse.contracts import DetectorType, Severity
from tests.sentinel.fixtures import make_toy_metrics


def test_score_to_severity_and_anomaly_id() -> None:
    assert score_to_severity(8.0) == Severity.CRITICAL
    assert score_to_severity(12.3) == Severity.CRITICAL
    assert score_to_severity(5.0) == Severity.HIGH
    assert score_to_severity(7.9) == Severity.HIGH
    assert score_to_severity(3.5) == Severity.MEDIUM
    assert score_to_severity(4.9) == Severity.MEDIUM
    assert score_to_severity(3.49) is None

    ts = datetime(2005, 6, 2, 10, 0, tzinfo=timezone.utc)
    aid = make_anomaly_id("bgl", DetectorType.RATE_SPIKE, "R02", ts)
    assert aid == "bgl:rate_spike:R02:20050602T1000"


@pytest.mark.parametrize("dataset", ["bgl", "openstack"])
def test_detect_rate_spikes_and_error_burst_on_toy_metrics(dataset: str) -> None:
    df = make_toy_metrics(dataset=dataset, days=3, spike_at="2005-06-02 10:00")
    train_end = datetime(2005, 6, 2, 9, 0, tzinfo=timezone.utc)
    baseline = fit_baseline(df, train_end=train_end)

    scan_df = df[df["window_start"] >= pd.Timestamp(train_end)]
    anomalies = detect_rate_spikes(scan_df, baseline)

    spike_ts = datetime(2005, 6, 2, 10, 0, tzinfo=timezone.utc)
    comp = "R02" if dataset == "bgl" else "nova-compute"

    detectors_found = {a.detector for a in anomalies}
    assert DetectorType.RATE_SPIKE in detectors_found
    assert DetectorType.ERROR_BURST in detectors_found

    # Only the injected spike window should fire on clean toy metrics
    assert all(a.window_start == spike_ts and a.component == comp for a in anomalies)
    assert all(a.severity == Severity.CRITICAL for a in anomalies)
    assert len({a.anomaly_id for a in anomalies}) == len(anomalies)


def test_error_burst_requires_at_least_three_errors() -> None:
    df = make_toy_metrics(dataset="bgl", days=2, spike_at=None)
    train_end = datetime(2005, 6, 2, 0, 0, tzinfo=timezone.utc)
    baseline = fit_baseline(df, train_end=train_end)

    # Construct a tiny-denominator window: 2 events, 2 errors -> error_rate = 1.0, error_count = 2
    tiny_row = pd.DataFrame(
        [
            {
                "window_start": pd.Timestamp("2005-06-02 10:00", tz="UTC"),
                "dataset": "bgl",
                "component": "R02",
                "event_count": 2,
                "error_count": 2,
                "fatal_count": 0,
                "error_rate": 1.0,
            }
        ]
    )
    anomalies = detect_rate_spikes(tiny_row, baseline)
    assert not any(a.detector == DetectorType.ERROR_BURST for a in anomalies)


def test_detect_rate_spikes_no_label_leakage() -> None:
    df = make_toy_metrics(dataset="bgl", days=3, spike_at="2005-06-02 10:00")
    train_end = datetime(2005, 6, 2, 9, 0, tzinfo=timezone.utc)
    baseline = fit_baseline(df, train_end=train_end)
    scan_df = df[df["window_start"] >= pd.Timestamp(train_end)]

    a1 = detect_rate_spikes(scan_df, baseline)
    a2 = detect_rate_spikes(scan_df.drop(columns=["alert_count"]), baseline)
    assert a1 == a2
