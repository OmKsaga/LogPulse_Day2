"""Tests for logpulse.data.incidents and logpulse.data.split."""
from __future__ import annotations

import json

import pandas as pd

from logpulse import config
from logpulse.contracts import INCIDENT_COLUMNS
from logpulse.data.incidents import build_ground_truth_incidents
from logpulse.data.split import compute_split, count_by_period


def _alert(ts, rack, kind="KERNDTLB"):
    return {"ts": ts, "component": rack, "is_alert": True, "alert_type": kind, "level": "FATAL"}


def test_bgl_incidents_grouped_by_rack_and_gap(events_factory):
    rows = [
        _alert("2005-06-01 00:00", "R00"),
        {"ts": "2005-06-01 00:03"},                                     # normal line in between: ignored
        _alert("2005-06-01 00:09", "R00", "KERNSTOR"),                  # 9 min later: same incident
        _alert("2005-06-01 00:25", "R00"),                              # 16 min later: new incident
        _alert("2005-06-01 00:05", "R01"),                              # other rack: own incident
    ]
    inc = build_ground_truth_incidents(events_factory(rows), "bgl")
    assert list(inc.columns) == INCIDENT_COLUMNS
    assert inc["incident_id"].tolist() == ["gt:bgl:R00:20050601T0000", "gt:bgl:R01:20050601T0005",
                                           "gt:bgl:R00:20050601T0025"]
    first = inc.iloc[0]
    assert first["alert_count"] == 2 and first["alert_types"] == ["KERNDTLB", "KERNSTOR"]
    assert first["end_ts"] == pd.Timestamp("2005-06-01 00:09", tz="UTC")
    assert first["first_event_id"] == "bgl:1"
    assert str(inc["start_ts"].dtype) == "datetime64[ns, UTC]"


def test_openstack_one_incident_per_instance(events_factory):
    a, b = "544fd51c-4edc-4780-baae-ba1d80a0acfc", "ae651dff-c7ad-43d6-ac96-bbcd820ccca8"
    lab = {"is_alert": True, "alert_type": "injected_failure", "component": "nova-compute"}
    rows = [
        {"ts": "2017-05-14 21:07:00", "instance_id": a, **lab},
        {"ts": "2017-05-14 21:07:30", "instance_id": a, **lab, "component": "nova-api", "level": "ERROR"},
        {"ts": "2017-05-14 21:08:00", "instance_id": a, **lab},
        {"ts": "2017-05-14 21:08:10", "instance_id": b, **lab},
        {"ts": "2017-05-14 21:09:00", "instance_id": None},
    ]
    inc = build_ground_truth_incidents(events_factory(rows, dataset="openstack"), "openstack")
    assert inc["incident_id"].tolist() == [f"gt:openstack:{a}", f"gt:openstack:{b}"]
    assert inc["component"].tolist() == ["nova-api", "nova-compute"]   # first WARNING/ERROR line, else default
    assert inc["alert_count"].tolist() == [3, 1]


def test_no_alerts_gives_empty_frame(events_factory):
    inc = build_ground_truth_incidents(events_factory([{"ts": "2005-06-01"}]), "bgl")
    assert inc.empty and list(inc.columns) == INCIDENT_COLUMNS


def test_split_and_counts(events_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    ev = events_factory([{"ts": "2005-06-01 00:00"}, {"ts": "2005-06-11 00:00"}])
    split = compute_split(ev, "bgl", "sample")
    assert split["train_end"] == pd.Timestamp("2005-06-07 00:00", tz="UTC").isoformat()   # 60% of 10 days
    saved = json.loads((tmp_path / "sample" / "bgl" / "split.json").read_text())
    assert saved == split and set(saved) == {"dataset", "source", "start", "train_end", "end"}

    inc = pd.DataFrame({"start_ts": pd.to_datetime(["2005-06-02", "2005-06-08", "2005-06-10"], utc=True)})
    assert count_by_period(inc, split) == {"train": 1, "test": 2}
    assert compute_split(ev, "bgl", "full", write=False) and not (tmp_path / "full").exists()
