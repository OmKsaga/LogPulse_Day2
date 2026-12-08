"""Day 2 tests (Person 3): incident grouping and correlation graph in oracle/correlation.py."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import types

import numpy as np
import pandas as pd
import pytest

import logpulse.agents.oracle.correlation as corr_mod
from logpulse.agents.oracle.correlation import (
    CORR_METRICS,
    build_correlation_graph,
    graph_to_edges,
    group_into_incidents,
    incident_edges,
)
from logpulse.contracts import Anomaly, CorrelatedIncident, DetectorType, Severity
from logpulse.io import load_models, save_models

BASE = datetime(2005, 11, 22, 10, 0, 0, tzinfo=timezone.utc)


def _anom(
    comp: str,
    offset_min: float,
    width_min: float = 5.0,
    *,
    dataset: str = "bgl",
    detector: DetectorType = DetectorType.ERROR_BURST,
    suffix: str = "",
) -> Anomaly:
    start = BASE + timedelta(minutes=offset_min)
    end = start + timedelta(minutes=width_min)
    aid = f"{dataset}:{detector.value}:{comp}:{start:%Y%m%dT%H%M%S}{suffix}"
    return Anomaly(
        anomaly_id=aid,
        dataset=dataset,
        component=comp,
        detector=detector,
        window_start=start,
        window_end=end,
        metric_name="error_count",
        observed=40.0,
        expected=2.0,
        score=8.5,
        severity=Severity.CRITICAL,
        template_ids=["bgl_T12"],
        summary=f"Error burst on {comp}",
        evidence=[],
    )


def test_group_into_incidents_empty():
    assert group_into_incidents([]) == []


def test_group_into_incidents_merges_nearby_cross_component_and_splits_distant():
    """3 min apart on R01 and R02 -> one incident; 30 min later on R03 -> second incident."""
    a1 = _anom("R01", offset_min=0, width_min=5)   # 10:00..10:05
    a2 = _anom("R02", offset_min=3, width_min=5)   # 10:03..10:08 (overlaps / 3 min after a1 start)
    a3 = _anom("R03", offset_min=38, width_min=5)  # 10:38..10:43 (30 min after 10:08 > 10 min gap)

    # Pass out of order to verify deterministic sorting & ID generation
    incidents = group_into_incidents([a3, a2, a1])
    assert len(incidents) == 2

    inc0, inc1 = incidents
    assert inc0.incident_id == "inc:bgl:20051122T1000:0"
    assert inc0.dataset == "bgl"
    assert inc0.start == a1.window_start
    assert inc0.end == a2.window_end
    assert inc0.components == ["R01", "R02"]  # ordered by first appearance
    assert inc0.anomaly_ids == [a1.anomaly_id, a2.anomaly_id]
    assert inc0.edges == [] and inc0.root_causes == [] and inc0.timeline == []

    assert inc1.incident_id == "inc:bgl:20051122T1038:0"
    assert inc1.components == ["R03"]
    assert inc1.anomaly_ids == [a3.anomaly_id]

    # Permutation invariance: exact same output regardless of input order
    assert group_into_incidents([a1, a2, a3]) == incidents


def test_group_into_incidents_respects_dataset_default_gaps_and_exact_boundary():
    # BGL default gap = 10 min: a2 starts at 10:15 (exact 10 min after a1.end=10:05) -> merged!
    # a3 starts at 10:31 (11 min after a2.end=10:20) -> split!
    b1 = _anom("R00", 0, 5, dataset="bgl")
    b2 = _anom("R01", 15, 5, dataset="bgl")
    b3 = _anom("R02", 31, 5, dataset="bgl")
    bgl_incs = group_into_incidents([b1, b2, b3])
    assert len(bgl_incs) == 2
    assert bgl_incs[0].components == ["R00", "R01"]

    # OpenStack default gap = 5 min: 6 min after end splits into 2 incidents
    o1 = _anom("nova-compute", 0, 1, dataset="openstack")
    o2 = _anom("nova-api", 7, 1, dataset="openstack")  # 6 min after o1.end=10:01 > 5 min
    os_incs = group_into_incidents([o1, o2])
    assert len(os_incs) == 2
    assert os_incs[0].dataset == "openstack"


def test_group_into_incidents_splits_groups_exceeding_six_hours():
    """Continuous 5-min bursts over 7 hours must split so no incident exceeds 6 hours."""
    # 84 back-to-back 5-min windows = 420 minutes = 7 hours (10:00 -> 17:00)
    chain = [_anom(f"R{i % 3:02d}", offset_min=5 * i, width_min=5) for i in range(84)]
    incidents = group_into_incidents(chain)
    assert len(incidents) == 2

    assert (incidents[0].end - incidents[0].start) == timedelta(hours=6)
    assert len(incidents[0].anomaly_ids) == 72  # 72 * 5 min = 360 min = 6 hours
    assert (incidents[1].end - incidents[1].start) == timedelta(hours=1)
    assert len(incidents[1].anomaly_ids) == 12


def test_group_into_incidents_unique_ids_in_same_minute_and_json_round_trip(tmp_path):
    """Two distinct groups starting inside the same minute get suffixes :0 and :1."""
    s1 = _anom("nova-api", offset_min=0.0, width_min=0.1, dataset="openstack", suffix="a")
    s2 = _anom("nova-compute", offset_min=0.5, width_min=0.1, dataset="openstack", suffix="b")

    incidents = group_into_incidents([s1, s2], gap_minutes=0)
    assert len(incidents) == 2
    assert incidents[0].incident_id == "inc:openstack:20051122T1000:0"
    assert incidents[1].incident_id == "inc:openstack:20051122T1000:1"
    assert len({inc.incident_id for inc in incidents}) == 2

    out_path = tmp_path / "incidents.json"
    save_models(out_path, incidents)
    assert load_models(out_path, CorrelatedIncident) == incidents


# --------------------------------------------------- Phase 3: correlation graph

def _make_lagged_metrics(n_windows: int = 20, lag_steps: int = 2) -> pd.DataFrame:
    """R01 leads R02 by ``lag_steps`` 5-min windows; R03 is unrelated orthogonal wave."""
    windows = pd.date_range(BASE, periods=n_windows, freq="5min")
    # Distinct multi-window burst on R01 starting at index 3
    signal = np.zeros(n_windows, dtype=float)
    signal[3:8] = [10.0, 45.0, 90.0, 30.0, 5.0]

    r01 = signal
    r02 = np.zeros(n_windows, dtype=float)
    r02[3 + lag_steps : 8 + lag_steps] = signal[3:8]

    # Orthogonal alternating pattern on R03 with near-zero correlation to the burst
    rng = np.random.default_rng(42)
    r03 = np.where(np.arange(n_windows) % 2 == 0, 2.0, 1.0) + rng.normal(0, 0.05, n_windows)
    # Zero out R03 during the burst region so correlation stays near zero
    r03[1:13] = 1.5

    rows = []
    for comp, arr in (("R01", r01), ("R02", r02), ("R03", r03)):
        for ws, val in zip(windows, arr):
            rows.append(
                {
                    "window_start": ws,
                    "dataset": "bgl",
                    "component": comp,
                    "error_count": float(val),
                    "error_rate": float(val) / 100.0,
                    "event_count": 100.0,
                }
            )
    return pd.DataFrame(rows)


def test_build_correlation_graph_detects_two_window_lead_and_ignores_unrelated():
    """R01 leads R02 by 2 windows (600s) -> edge R01 -> R02, lag_seconds == 600, strength > 0.8."""
    assert CORR_METRICS == {"bgl": "error_count", "openstack": "event_count"}
    df = _make_lagged_metrics(n_windows=20, lag_steps=2)

    graph = build_correlation_graph(df, ["R01", "R02"], max_lag_minutes=25, min_strength=0.3)
    assert set(graph.nodes) == {"R01", "R02"}
    assert graph.has_edge("R01", "R02")
    assert not graph.has_edge("R02", "R01")

    edges = graph_to_edges(graph)
    assert len(edges) == 1
    edge = edges[0]
    assert edge.source == "R01" and edge.target == "R02"
    assert edge.lag_seconds == 600.0
    assert edge.strength > 0.8
    assert edge.method == "lagged_xcorr"

    # Unrelated series (R01 vs R03 with higher min_strength or independent noise) -> no edge
    rng = np.random.default_rng(2026)
    windows = pd.date_range(BASE, periods=30, freq="5min")
    uncorr = pd.DataFrame(
        [
            {"window_start": ws, "dataset": "bgl", "component": "A", "error_count": float(v)}
            for ws, v in zip(windows, np.sin(np.linspace(0, 4 * np.pi, 30)))
        ]
        + [
            {"window_start": ws, "dataset": "bgl", "component": "B", "error_count": 5.0}
            for ws in windows
        ]
    )
    g_none = build_correlation_graph(uncorr, ["A", "B"], max_lag_minutes=15, min_strength=0.3)
    assert g_none.number_of_edges() == 0
    assert graph_to_edges(g_none) == []


def test_build_correlation_graph_refuses_leaky_metric():
    df = _make_lagged_metrics()
    df["alert_count"] = 1.0
    with pytest.raises(ValueError):
        build_correlation_graph(df, ["R01", "R02"], max_lag_minutes=15, metric="alert_count")


def test_incident_edges_three_tiers_openstack_trace_bgl_xcorr_and_short_co_occurrence(monkeypatch):
    # --- Tier 1: OpenStack request_trace via instance_id bridge ---
    os_events = pd.DataFrame(
        [
            {
                "timestamp": BASE + timedelta(seconds=10),
                "component": "nova-api",
                "request_id": "req-abc",
                "instance_id": None,
            },
            {
                "timestamp": BASE + timedelta(seconds=10.25),
                "component": "nova-compute",
                "request_id": "req-abc",
                "instance_id": "inst-fail-1",
            },
        ]
    )
    fake_store_os = types.SimpleNamespace(
        load_events=lambda *a, **kw: os_events,
        load_metrics=lambda *a, **kw: pd.DataFrame(),
    )
    monkeypatch.setattr(corr_mod, "import_module", lambda name: fake_store_os)

    os_inc = CorrelatedIncident(
        incident_id="inc:openstack:20051122T1000:0",
        dataset="openstack",
        start=BASE,
        end=BASE + timedelta(minutes=2),
        components=["nova-compute", "nova-api"],
        anomaly_ids=["a1"],
    )
    g_os, edges_os = incident_edges(os_inc, "openstack", "sample")
    assert len(edges_os) == 1
    assert edges_os[0].method == "request_trace"
    assert (edges_os[0].source, edges_os[0].target) == ("nova-api", "nova-compute")
    assert edges_os[0].lag_seconds == pytest.approx(0.25)
    assert g_os.has_edge("nova-api", "nova-compute")

    # --- Tier 2: BGL lagged_xcorr (>= 4 windows) ---
    lag_df = _make_lagged_metrics(n_windows=20, lag_steps=2)
    fake_store_bgl = types.SimpleNamespace(
        load_events=lambda *a, **kw: pd.DataFrame(),
        load_metrics=lambda *a, **kw: lag_df,
    )
    monkeypatch.setattr(corr_mod, "import_module", lambda name: fake_store_bgl)

    bgl_inc = CorrelatedIncident(
        incident_id="inc:bgl:20051122T1015:0",
        dataset="bgl",
        start=BASE + timedelta(minutes=15),
        end=BASE + timedelta(minutes=50),
        components=["R01", "R02"],
        anomaly_ids=["a1", "a2"],
    )
    g_bgl, edges_bgl = incident_edges(bgl_inc, "bgl", "sample")
    assert len(edges_bgl) == 1
    assert edges_bgl[0].method == "lagged_xcorr"
    assert (edges_bgl[0].source, edges_bgl[0].target) == ("R01", "R02")
    assert edges_bgl[0].lag_seconds == 600.0

    # --- Tier 3: Short series (< 4 windows) -> co_occurrence fallback ---
    a1 = _anom("R01", offset_min=0, width_min=5)
    a2 = _anom("R02", offset_min=5, width_min=5)
    short_inc = group_into_incidents([a1, a2])[0]
    short_metrics = lag_df.loc[lag_df["window_start"].isin(lag_df["window_start"].unique()[:2])]
    fake_store_short = types.SimpleNamespace(
        load_events=lambda *a, **kw: pd.DataFrame(),
        load_metrics=lambda *a, **kw: short_metrics,
    )
    monkeypatch.setattr(corr_mod, "import_module", lambda name: fake_store_short)

    g_co, edges_co = incident_edges(short_inc, "bgl", "sample", anomalies=[a1, a2])
    assert len(edges_co) == 1
    assert edges_co[0].method == "co_occurrence"
    assert (edges_co[0].source, edges_co[0].target) == ("R01", "R02")
    assert edges_co[0].lag_seconds == 300.0
    assert g_co.has_edge("R01", "R02")
