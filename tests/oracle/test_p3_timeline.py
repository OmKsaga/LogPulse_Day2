"""Phase 8 tests (Person 3): Oracle build_timeline on toy data."""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from logpulse.agents.oracle.timeline import build_timeline
from logpulse.contracts import (
    Anomaly,
    DetectorType,
    EvidenceRef,
    Prediction,
    RiskLevel,
    Severity,
    TimelineEvent,
)
from logpulse.io import load_models, save_models


def _ts(hhmmss: str) -> datetime:
    hh, mm, ss = (int(x) for x in hhmmss.split(":"))
    return datetime(2017, 5, 14, hh, mm, ss, tzinfo=timezone.utc)


def _sample_anomalies() -> list[Anomaly]:
    ev_ref = EvidenceRef(
        event_id="openstack:abnormal:42",
        timestamp=_ts("20:01:10"),
        component="nova-compute",
        template_id="openstack_T12",
        level="ERROR",
        snippet="Instance failed to spawn",
    )
    a_later = Anomaly(
        anomaly_id="openstack:latency_spike:nova-api:20170514T2002",
        dataset="openstack",
        component="nova-api",
        detector=DetectorType.LATENCY_SPIKE,
        window_start=_ts("20:02:00"),
        window_end=_ts("20:03:00"),
        metric_name="latency_p95_s",
        observed=1.85,
        expected=0.25,
        score=6.4,
        severity=Severity.HIGH,
        template_ids=["openstack_T5"],
        summary="API p95 latency spiked on nova-api",
        evidence=[],
    )
    a_earlier = Anomaly(
        anomaly_id="openstack:error_burst:nova-compute:20170514T2001",
        dataset="openstack",
        component="nova-compute",
        detector=DetectorType.ERROR_BURST,
        window_start=_ts("20:01:00"),
        window_end=_ts("20:02:00"),
        metric_name="error_rate",
        observed=0.35,
        expected=0.01,
        score=9.1,
        severity=Severity.CRITICAL,
        template_ids=["openstack_T12"],
        summary="Error burst on nova-compute",
        evidence=[ev_ref],
    )
    return [a_later, a_earlier]


def test_build_timeline_sorts_anomalies_and_predictions_chronologically():
    anoms = _sample_anomalies()
    pred = Prediction(
        prediction_id="pred:openstack:nova-compute:20170514T2003",
        dataset="openstack",
        component="nova-compute",
        as_of=_ts("20:03:00"),
        risk_score=0.88,
        risk_level=RiskLevel.HIGH,
        ttf_minutes=7.0,
        ttf_lower_minutes=4.0,
        ttf_upper_minutes=12.0,
        explanation="Compute error burst matches VM spawn failure precursor",
        evidence=anoms[1].evidence,
    )

    tl = build_timeline(anoms, events=None, predictions=[pred])
    assert len(tl) == 3
    assert [item.kind for item in tl] == ["anomaly", "anomaly", "prediction"]
    assert [item.ref_id for item in tl] == [
        "openstack:error_burst:nova-compute:20170514T2001",
        "openstack:latency_spike:nova-api:20170514T2002",
        "pred:openstack:nova-compute:20170514T2003",
    ]
    assert tl[0].timestamp < tl[1].timestamp < tl[2].timestamp
    assert "[CRITICAL]" in tl[0].label
    assert "TTF ~7m" in tl[2].label


def test_build_timeline_caps_logs_prioritizes_cited_and_errors_and_redacts_ips():
    anoms = _sample_anomalies()
    # Create 25 INFO noise lines + 1 FATAL line + 1 cited INFO line (with an IPv4 address to redact)
    rows = [
        {
            "event_id": f"openstack:noise:{i}",
            "timestamp": _ts("20:00:00") + pd.Timedelta(seconds=i),
            "component": "nova-api",
            "level": "INFO",
            "message": f"GET /v2/servers status: 200 ({i})",
            "is_alert": False,
        }
        for i in range(25)
    ]
    rows.append(
        {
            "event_id": "openstack:abnormal:42",  # cited in anoms[1].evidence!
            "timestamp": _ts("20:01:10"),
            "component": "nova-compute",
            "level": "INFO",
            "message": "Connection to 172.16.96.116 dropped during spawn",
            "is_alert": True,
        }
    )
    rows.append(
        {
            "event_id": "openstack:fatal:1",
            "timestamp": _ts("20:01:30"),
            "component": "nova-compute",
            "level": "FATAL",
            "message": "Hypervisor libvirtd crashed",
            "is_alert": True,
        }
    )
    events = pd.DataFrame(rows)

    tl = build_timeline(anoms, events=events, max_log_items=5)
    log_items = [e for e in tl if e.kind == "log"]
    assert len(log_items) == 5

    log_ids = {e.ref_id for e in log_items}
    assert "openstack:abnormal:42" in log_ids, "cited evidence line must survive max_log_items truncation"
    assert "openstack:fatal:1" in log_ids, "FATAL line must survive max_log_items truncation"

    cited_item = next(e for e in log_items if e.ref_id == "openstack:abnormal:42")
    assert "172.16.96.116" not in cited_item.label and "<IP>" in cited_item.label

    # Chronological monotonicity across mixed log and anomaly events
    assert [e.timestamp for e in tl] == sorted(e.timestamp for e in tl)

    # Anti-leakage: poisoning or dropping is_alert changes nothing
    tl_clean = build_timeline(anoms, events=events.drop(columns=["is_alert"]), max_log_items=5)
    tl_poisoned = build_timeline(anoms, events=events.assign(is_alert=True), max_log_items=5)
    assert tl == tl_clean == tl_poisoned


def test_build_timeline_empty_and_contract_round_trip(tmp_path):
    assert build_timeline([]) == []
    tl = build_timeline(_sample_anomalies())
    path = tmp_path / "timeline.json"
    save_models(path, tl)
    assert load_models(path, TimelineEvent) == tl
