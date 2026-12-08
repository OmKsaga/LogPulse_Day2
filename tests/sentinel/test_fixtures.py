"""Tests for Sentinel toy fixtures (Phase 1)."""
from __future__ import annotations

import pandas as pd
import pytest

from logpulse.contracts import EVENT_COLUMNS, METRIC_COLUMNS
from tests.sentinel.fixtures import make_toy_events, make_toy_metrics


@pytest.mark.parametrize("dataset", ["bgl", "openstack"])
def test_toy_metrics_schema_and_signals(dataset: str) -> None:
    df = make_toy_metrics(dataset=dataset, days=3, spike_at="2005-06-02 10:00")

    assert list(df.columns) == METRIC_COLUMNS
    assert pd.api.types.is_datetime64_any_dtype(df["window_start"])
    assert df["window_start"].dt.tz is not None
    assert df["component"].nunique() == 2
    assert (df["error_rate"] >= 0).all() and (df["error_rate"] <= 1).all()

    # Daily rhythm: busy hours (08:00-17:59) should have higher median event_count than quiet hours
    hours = df["window_start"].dt.hour
    busy_med = df.loc[hours.between(8, 17), "event_count"].median()
    quiet_med = df.loc[~hours.between(8, 17), "event_count"].median()
    assert busy_med > quiet_med

    # Injected spike exists at spike_at
    spike_row = df[df["window_start"] == pd.Timestamp("2005-06-02 10:00", tz="UTC")]
    assert not spike_row.empty
    assert spike_row["error_count"].max() >= 40


@pytest.mark.parametrize("dataset", ["bgl", "openstack"])
def test_toy_events_schema_and_signals(dataset: str) -> None:
    new_ts = "2005-06-03 04:00" if dataset == "bgl" else "2017-05-17 04:00"
    df = make_toy_events(dataset=dataset, n=2000, new_template_at=new_ts)

    assert len(df) == 2000
    assert list(df.columns) == EVENT_COLUMNS
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
    assert df["timestamp"].dt.tz is not None
    assert df["timestamp"].is_monotonic_increasing
    assert df["event_id"].is_unique
    assert df["component"].nunique() == 2

    # Daily rhythm: busy hours have more events per hour than quiet hours
    hours = df["timestamp"].dt.hour
    busy_rate = hours.between(8, 17).sum() / 10.0
    quiet_rate = (~hours.between(8, 17)).sum() / 14.0
    assert busy_rate > quiet_rate

    # Never-seen template appears exactly once at new_template_at
    new_tpl_id = f"{dataset}_T99"
    new_rows = df[df["template_id"] == new_tpl_id]
    assert len(new_rows) == 1
    assert new_rows.iloc[0]["timestamp"] == pd.Timestamp(new_ts, tz="UTC")
