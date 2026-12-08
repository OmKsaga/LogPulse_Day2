"""Phase 8 tests (Person 3): OpenStack request and instance tracing (trace_requests)."""
from __future__ import annotations

import pandas as pd
import pytest

from logpulse.agents.oracle.correlation import trace_requests
from logpulse.contracts import CorrelationEdge
from logpulse.io import load_models, save_models

BASE_TS = pd.Timestamp("2017-05-14 20:00:00", tz="UTC")


def _row(offset_s: float, component: str, req_id: str | None, inst_id: str | None = None) -> dict:
    return {
        "timestamp": BASE_TS + pd.Timedelta(seconds=offset_s),
        "component": component,
        "request_id": req_id,
        "instance_id": inst_id,
    }


def test_trace_requests_builds_three_service_chain_with_strength_and_median_lag():
    """req-1 and req-2 traverse api -> scheduler -> compute; req-3 only traverses api -> scheduler."""
    events = pd.DataFrame(
        [
            # req-1: api (0.0s) -> scheduler (0.2s) -> compute (0.7s), plus a later api return log at 1.0s
            _row(0.0, "nova-api", "req-1", "inst-a"),
            _row(0.2, "nova-scheduler", "req-1", "inst-a"),
            _row(0.7, "nova-compute", "req-1", "inst-a"),
            _row(1.0, "nova-api", "req-1", "inst-a"),  # repeat service must not create self/back loop
            # req-2: api (10.0s) -> scheduler (10.4s) -> compute (11.1s)
            _row(10.0, "nova-api", "req-2", "inst-b"),
            _row(10.4, "nova-scheduler", "req-2", "inst-b"),
            _row(11.1, "nova-compute", "req-2", "inst-b"),
            # req-3: api (20.0s) -> scheduler (20.3s) only
            _row(20.0, "nova-api", "req-3", "inst-c"),
            _row(20.3, "nova-scheduler", "req-3", "inst-c"),
        ]
    )

    edges = trace_requests(events, ["req-1", "req-2", "req-3"], id_column="request_id")
    by_hop = {(e.source, e.target): e for e in edges}
    assert set(by_hop) == {
        ("nova-api", "nova-scheduler"),
        ("nova-scheduler", "nova-compute"),
    }

    e1 = by_hop[("nova-api", "nova-scheduler")]
    assert e1.method == "request_trace"
    assert e1.strength == pytest.approx(1.0)  # 3 of 3 requests
    assert e1.lag_seconds == pytest.approx(0.3)  # median of [0.2, 0.4, 0.3]

    e2 = by_hop[("nova-scheduler", "nova-compute")]
    assert e2.method == "request_trace"
    assert e2.strength == pytest.approx(2 / 3, abs=1e-4)  # 2 of 3 requests
    assert e2.lag_seconds == pytest.approx(0.6)  # median of [0.5, 0.7]


def test_trace_requests_direct_instance_id_and_real_openstack_request_id_bridge():
    """Tests both direct multi-service instance_id AND OpenStack's compute-only instance_id bridge."""
    events = pd.DataFrame(
        [
            # Instance 1: direct instance_id present in both nova-api and nova-compute
            _row(0.0, "nova-api", None, "inst-direct"),
            _row(0.25, "nova-compute", None, "inst-direct"),
            # Instance 2 (real OpenStack shape): nova-compute logs [instance: uuid] earlier on a
            # compute-only background daemon req-daemon, and later a real API call req-api logs on
            # nova-api (t=100.0) WITHOUT instance_id, then on nova-compute (t=100.20) WITH instance_id!
            _row(10.0, "nova-compute", "req-daemon", "inst-bridged"),
            _row(100.0, "nova-api", "req-api", None),
            _row(100.20, "nova-compute", "req-api", "inst-bridged"),
        ]
    )

    edges = trace_requests(events, ["inst-direct", "inst-bridged"], id_column="instance_id")
    assert len(edges) == 1
    edge = edges[0]
    assert (edge.source, edge.target) == ("nova-api", "nova-compute")
    assert edge.strength == pytest.approx(1.0)  # both instances show nova-api -> nova-compute!
    assert edge.lag_seconds == pytest.approx(0.225)  # median of [0.25, 0.20]
    assert edge.method == "request_trace"


def test_trace_requests_deduplicates_ids_and_handles_edge_cases(tmp_path):
    events = pd.DataFrame(
        [
            _row(0.0, "nova-api", "req-1"),
            _row(0.5, "nova-compute", "req-1"),
            _row(5.0, "nova-compute", "req-single"),  # single service -> 0 hops
        ]
    )

    # Duplicate IDs in input list do not double-count
    edges = trace_requests(events, ["req-1", "req-1", "req-single"])
    assert len(edges) == 1
    assert edges[0].strength == pytest.approx(0.5)  # 1 of 2 unique queried IDs

    # Empty / missing column guards
    assert trace_requests(events, []) == []
    assert trace_requests(events.iloc[0:0], ["req-1"]) == []
    assert trace_requests(events, ["req-1"], id_column="nonexistent_col") == []

    # Contract serialization round-trip
    out = tmp_path / "edges.json"
    save_models(out, edges)
    assert load_models(out, CorrelationEdge) == edges
