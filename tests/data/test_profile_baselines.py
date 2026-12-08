"""Tests for logpulse.data.profile and logpulse.data.baselines (Person 1, Phase 7)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from logpulse import config
from logpulse.data.baselines import (
    best_threshold_scores,
    binary_scores,
    make_sequences,
    nearest_cosine_distance,
    new_event_lead_time,
    new_events_per_event,
    sequence_table,
)
from logpulse.data.profile import dataset_profile, write_profile
from logpulse.data.templates import assign_templates

PROFILE_KEYS = {"dataset", "source", "n_events", "start", "end", "days", "components", "levels", "sources",
                "top_templates", "alert_share", "alert_types", "incidents", "events_per_day", "notes"}


def test_profile_keys_and_values(processed, tmp_path, monkeypatch):
    p = dataset_profile("bgl", "sample")
    assert set(p) == PROFILE_KEYS
    assert p["n_events"] == 4 and p["levels"] == {"INFO": 3, "WARNING": 0, "ERROR": 0, "FATAL": 1}
    assert p["components"][0] == {"component": "R00", "events": 2, "errors": 1, "alerts": 1}
    assert p["alert_types"] == {"KERNDTLB": 1} and p["alert_share"] == 0.25
    assert p["incidents"]["total"] == 1 and p["incidents"]["train"] + p["incidents"]["test"] == 1
    assert p["events_per_day"] == [{"date": "2005-06-01", "events": 4, "alerts": 1}]
    assert {"template_id", "template", "count", "dominant_level"} == set(p["top_templates"][0])

    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "out")
    write_profile("bgl", "sample")
    saved = json.loads((tmp_path / "out" / "sample" / "bgl" / "profile.json").read_text())
    assert saved["n_events"] == 4


def test_binary_and_best_threshold_scores():
    s = binary_scores([1, 1, 0, 0], [1, 0, 1, 0])
    assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (1, 1, 1, 1) and s["f1"] == 0.5
    best = best_threshold_scores([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert best["f1"] == 1.0 and 0.2 < best["threshold"] <= 0.8
    assert best_threshold_scores([1, 1], [0.1, 0.2])["f1"] is None


def _bgl_events(events_factory):
    rows = [
        {"ts": "2005-06-01 00:00", "component": "R00"},                                   # train, normal
        {"ts": "2005-06-01 00:10", "component": "R00", "message": "data TLB error interrupt",
         "is_alert": True, "alert_type": "KERNDTLB", "level": "FATAL"},                    # train alert
        {"ts": "2005-06-02 00:00", "component": "R00"},
        {"ts": "2005-06-09 10:00", "component": "R01", "message": "new benign thing"},     # test, new, normal
        {"ts": "2005-06-09 10:30", "component": "R01", "message": "data TLB error interrupt",
         "is_alert": True, "alert_type": "KERNDTLB", "level": "FATAL"},                    # test alert
        {"ts": "2005-06-10 00:00", "component": "R00"},
    ]
    events, _ = assign_templates(events_factory(rows), "bgl")
    return events


def test_new_events_per_event(events_factory):
    ev = _bgl_events(events_factory)
    train = (ev["timestamp"] < pd.Timestamp("2005-06-05", tz="UTC")).to_numpy()
    s = new_events_per_event(ev, train, ~train)
    # alert template only seen in training as an alert -> unknown -> flagged (TP); benign new line -> FP
    assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (1, 1, 0, 1)
    assert s["known_templates"] == 1


def test_new_event_lead_time(events_factory):
    ev = _bgl_events(events_factory)
    inc = pd.DataFrame({"component": ["R01"], "start_ts": [pd.Timestamp("2005-06-09 10:30", tz="UTC")]})
    lt = new_event_lead_time(ev, inc, pd.Timestamp("2005-06-05", tz="UTC"), lookback_min=60)
    assert lt["warned_incidents"] == 1 and lt["median_lead_min"] == pytest.approx(30.0)
    lt = new_event_lead_time(ev, inc, pd.Timestamp("2005-06-05", tz="UTC"), lookback_min=20)
    assert lt["warned_incidents"] == 0 and lt["median_lead_min"] is None


def test_sequences_and_cosine_distance(events_factory):
    ev = _bgl_events(events_factory)
    seqs = sequence_table(make_sequences(ev, "bgl"))
    assert len(seqs) == 4 and seqs["anomalous"].sum() == 2                    # (rack, hour); 00:00+00:10 share one

    train = sparse.csr_matrix(np.array([[1, 0, 0], [0, 2, 0]], dtype=float))
    test = sparse.csr_matrix(np.array([[3, 0, 0], [0, 0, 1], [1, 1, 0]], dtype=float))
    d = nearest_cosine_distance(test, train)
    assert d[0] == pytest.approx(0) and d[1] == pytest.approx(1) and d[2] == pytest.approx(1 - 1 / np.sqrt(2))
