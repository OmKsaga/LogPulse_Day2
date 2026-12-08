"""Tests for logpulse.data.metrics (Person 1, Phase 5)."""
from __future__ import annotations

import pandas as pd
import pytest

from logpulse.contracts import METRIC_COLUMNS
from logpulse.data.metrics import build_window_metrics, is_corrected_error
from logpulse.data.templates import assign_templates


def _bgl(events_factory):
    rows = [
        {"ts": "2005-06-01 00:00:10", "component": "R00"},                                       # corrected
        {"ts": "2005-06-01 00:01:00", "component": "R00", "level": "FATAL", "message": "data TLB error interrupt",
         "is_alert": True, "alert_type": "KERNDTLB"},
        {"ts": "2005-06-01 00:02:00", "component": "R01", "message": "CE sym 2, at 0x0b85eee0, mask 0x05"},
        {"ts": "2005-06-01 00:04:59", "component": "R00", "level": "ERROR", "message": "Can not get assembly information"},
        # 00:05 and 00:10 windows: nothing at all
        {"ts": "2005-06-01 00:15:30", "component": "R01", "level": "WARNING", "message": "Node card is not fully functional"},
    ]
    events, _ = assign_templates(events_factory(rows), "bgl")
    return build_window_metrics(events, "bgl")


def test_schema_and_ranges(events_factory):
    m = _bgl(events_factory)
    assert list(m.columns) == METRIC_COLUMNS
    assert str(m["window_start"].dtype) == "datetime64[ns, UTC]"
    assert m["error_rate"].between(0, 1).all()
    assert m["event_count"].sum() == 5 and m["alert_count"].sum() == 1


def test_zero_filled_windows_for_every_component(events_factory):
    m = _bgl(events_factory)
    windows = pd.date_range("2005-06-01 00:00", "2005-06-01 00:15", freq="5min", tz="UTC")
    assert len(m) == len(windows) * 2                                        # 4 windows x {R00, R01}
    quiet = m[m["window_start"] == pd.Timestamp("2005-06-01 00:05", tz="UTC")]
    assert len(quiet) == 2 and (quiet["event_count"] == 0).all() and (quiet["error_rate"] == 0).all()


def test_counts_in_one_window(events_factory):
    m = _bgl(events_factory).set_index(["window_start", "component"])
    r00 = m.loc[(pd.Timestamp("2005-06-01 00:00", tz="UTC"), "R00")]
    assert r00["event_count"] == 3
    assert (r00["info_count"], r00["error_count"], r00["fatal_count"]) == (1, 1, 1)
    assert r00["error_rate"] == pytest.approx(2 / 3)
    assert r00["corrected_error_count"] == 1
    assert r00["unique_templates"] == 3 and r00["new_template_count"] == 3
    assert r00["alert_count"] == 1
    assert pd.isna(r00["latency_p95_s"]) and r00["http_5xx_count"] == 0
    r01 = m.loc[(pd.Timestamp("2005-06-01 00:00", tz="UTC"), "R01")]
    assert r01["corrected_error_count"] == 1                                 # "CE sym ..."


def test_new_template_counted_only_in_first_window(events_factory):
    rows = [{"ts": "2005-06-01 00:00:00"}, {"ts": "2005-06-01 00:07:00"}, {"ts": "2005-06-01 00:12:00"}]
    events, _ = assign_templates(events_factory(rows), "bgl")
    m = build_window_metrics(events, "bgl")
    assert m["new_template_count"].tolist() == [1, 0, 0]
    assert m["unique_templates"].tolist() == [1, 1, 1]


def test_openstack_api_metrics(events_factory):
    api = 'x "GET /v2/servers HTTP/1.1" status: {} len: 1 time: {}'
    rows = [{"ts": f"2017-05-14 10:00:{s:02d}", "component": "nova-api", "status_code": code, "latency_s": lat,
             "message": api.format(code, lat)}
            for s, code, lat in [(1, 200, 0.1), (2, 200, 0.2), (3, 404, 0.3), (4, 500, 2.0)]]
    rows.append({"ts": "2017-05-14 10:00:30", "component": "nova-compute", "duration_s": 19.0,
                 "message": "Took 19.0 seconds to spawn the instance on the hypervisor."})
    events, _ = assign_templates(events_factory(rows, dataset="openstack"), "openstack")
    m = build_window_metrics(events, "openstack").set_index("component")
    assert m.loc["nova-api", "http_4xx_count"] == 1 and m.loc["nova-api", "http_5xx_count"] == 1
    assert m.loc["nova-api", "latency_p95_s"] == pytest.approx(pd.Series([0.1, 0.2, 0.3, 2.0]).quantile(0.95))
    assert m.loc["nova-compute", "duration_p95_s"] == pytest.approx(19.0)
    assert (m["corrected_error_count"] == 0).all()


def test_custom_window_and_empty(events_factory):
    rows = [{"ts": "2005-06-01 00:00:00"}, {"ts": "2005-06-01 00:59:00"}]
    events, _ = assign_templates(events_factory(rows), "bgl")
    assert len(build_window_metrics(events, "bgl", window="1h")) == 1
    empty = build_window_metrics(events.iloc[0:0], "bgl")
    assert list(empty.columns) == METRIC_COLUMNS and empty.empty


def test_is_corrected_error():
    s = pd.Series(["instruction cache parity error corrected", "CE sym 2, at 0x0", "data TLB error", None])
    assert is_corrected_error(s).tolist() == [True, True, False, False]
