"""Unit tests for Failure DNA mining (Day 2 Phase 2)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from logpulse import config
from logpulse.agents.oracle.patterns import (
    FailurePattern,
    load_patterns,
    match_patterns,
    mine_failure_patterns,
    precursor_sequences,
    save_patterns,
)
from logpulse.contracts import EVENT_COLUMNS, INCIDENT_COLUMNS, LEAKY_COLUMNS


def _make_dna_dataset() -> tuple[pd.DataFrame, pd.DataFrame, datetime]:
    rows: list[dict] = []
    inc_rows: list[dict] = []
    eid = 0

    def _add(ts_str: str, comp: str, tid: str, tmpl: str, lvl: str = "INFO", is_alert: bool = False) -> None:
        nonlocal eid
        eid += 1
        rows.append(
            {
                "event_id": f"bgl:{eid}",
                "dataset": "bgl",
                "line_no": eid,
                "timestamp": pd.Timestamp(ts_str, tz="UTC"),
                "component": comp,
                "location": f"{comp}-M1-N0-C:J12-U11",
                "source": "KERNEL",
                "level": lvl,
                "raw_level": lvl,
                "template_id": tid,
                "template": tmpl,
                "message": tmpl,
                "request_id": None,
                "instance_id": None,
                "latency_s": float("nan"),
                "status_code": float("nan"),
                "duration_s": float("nan"),
                "is_alert": is_alert,
                "alert_type": "KERNDTLB" if is_alert else None,
            }
        )

    # Background windows where NOISE appears in every window (>50% of all windows)
    for h in range(10):
        _add(f"2005-06-01 {h:02d}:00:00", "R02", "NOISE", "heartbeat ok")

    # 3 train incidents preceded by A -> B -> C (with NOISE interleaved!)
    incident_hours = [1, 4, 7]
    for idx, h in enumerate(incident_hours):
        _add(f"2005-06-01 {h:02d}:10:00", "R02", "A", "parity warning", "WARNING")
        _add(f"2005-06-01 {h:02d}:15:00", "R02", "NOISE", "heartbeat ok")
        _add(f"2005-06-01 {h:02d}:20:00", "R02", "B", "cache error count rising", "WARNING")
        _add(f"2005-06-01 {h:02d}:25:00", "R02", "C", "kernel assertion", "ERROR")
        inc_start = pd.Timestamp(f"2005-06-01 {h:02d}:40:00", tz="UTC")
        inc_rows.append(
            {
                "incident_id": f"gt:bgl:R02:{idx}",
                "dataset": "bgl",
                "component": "R02",
                "start_ts": inc_start,
                "end_ts": inc_start + pd.Timedelta(minutes=5),
                "alert_count": 3,
                "alert_types": ["KERNDTLB"],
                "first_event_id": f"bgl:{eid}",
            }
        )

    # Post-train_end sequence D -> E -> F that MUST be ignored when train_end is 12:00
    train_end = datetime(2005, 6, 1, 12, 0, tzinfo=timezone.utc)
    for idx, h in enumerate([13, 15, 17]):
        _add(f"2005-06-01 {h:02d}:05:00", "R02", "D", "post train step 1")
        _add(f"2005-06-01 {h:02d}:10:00", "R02", "E", "post train step 2")
        _add(f"2005-06-01 {h:02d}:15:00", "R02", "F", "post train step 3")
        inc_start = pd.Timestamp(f"2005-06-01 {h:02d}:30:00", tz="UTC")
        inc_rows.append(
            {
                "incident_id": f"gt:bgl:R02:post:{idx}",
                "dataset": "bgl",
                "component": "R02",
                "start_ts": inc_start,
                "end_ts": inc_start + pd.Timedelta(minutes=5),
                "alert_count": 2,
                "alert_types": ["KERNDTLB"],
                "first_event_id": f"bgl:{eid}",
            }
        )

    events = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    incidents = pd.DataFrame(inc_rows, columns=INCIDENT_COLUMNS)
    return events, incidents, train_end


def test_mine_failure_patterns_abc_filters_noise_and_respects_train_end() -> None:
    events, incidents, train_end = _make_dna_dataset()

    patterns = mine_failure_patterns(
        events=events,
        incidents=incidents,
        lookback_minutes=60,
        max_len=5,
        min_support=3,
        train_end=train_end,
    )

    assert len(patterns) == 1
    pat = patterns[0]
    assert pat.steps == ["A", "B", "C"]
    assert pat.support == 3
    assert pat.failure_rate == pytest.approx(1.0)
    assert pat.median_lead_minutes == pytest.approx(15.0)
    assert "NOISE" not in pat.steps
    assert len(pat.examples) == 3

    # Ensure post-train_end pattern [D, E, F] was not mined
    assert all(p.steps != ["D", "E", "F"] for p in patterns)

    # Leak invariance: dropping LEAKY_COLUMNS yields identical patterns
    clean_events = events.drop(columns=[c for c in LEAKY_COLUMNS if c in events.columns])
    patterns_clean = mine_failure_patterns(
        events=clean_events,
        incidents=incidents,
        lookback_minutes=60,
        max_len=5,
        min_support=3,
        train_end=train_end,
    )
    assert patterns_clean == patterns


def test_precursor_sequences_dedupe_and_save_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events, incidents, train_end = _make_dna_dataset()
    train_ev = events[events["timestamp"] < pd.Timestamp(train_end)]
    train_inc = incidents[incidents["start_ts"] < pd.Timestamp(train_end)]

    seqs = precursor_sequences(train_ev, train_inc, lookback_minutes=60, dedupe=True)
    assert len(seqs) == 3
    assert all("A" in s[1] and "B" in s[1] and "C" in s[1] for s in seqs)

    patterns = mine_failure_patterns(train_ev, train_inc, lookback_minutes=60)
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "outputs")
    out = save_patterns("bgl", "sample", patterns)
    assert out.exists()
    loaded = load_patterns("bgl", "sample")
    assert len(loaded) == len(patterns)
    assert isinstance(loaded[0], FailurePattern)
    assert loaded[0].steps == ["A", "B", "C"]


def test_match_patterns_prefix_and_ranking() -> None:
    patterns = [
        FailurePattern(
            pattern_id="bgl:fp:001",
            dataset="bgl",
            steps=["A", "B", "C"],
            step_labels=["a", "b", "c"],
            support=5,
            failure_rate=0.9,
            median_lead_minutes=15.0,
        ),
        FailurePattern(
            pattern_id="bgl:fp:002",
            dataset="bgl",
            steps=["X", "Y", "Z"],
            step_labels=["x", "y", "z"],
            support=4,
            failure_rate=0.6,
            median_lead_minutes=20.0,
        ),
    ]
    recent = pd.DataFrame(
        [
            {"event_id": "bgl:1", "component": "R02", "timestamp": pd.Timestamp("2005-06-01 10:00+00:00"), "template_id": "A"},
            {"event_id": "bgl:2", "component": "R02", "timestamp": pd.Timestamp("2005-06-01 10:05+00:00"), "template_id": "B"},
            {"event_id": "bgl:3", "component": "R04", "timestamp": pd.Timestamp("2005-06-01 10:01+00:00"), "template_id": "X"},
            {"event_id": "bgl:4", "component": "R05", "timestamp": pd.Timestamp("2005-06-01 10:01+00:00"), "template_id": "A"},
        ]
    )
    matches = match_patterns(recent, patterns, min_steps=2)
    assert len(matches) == 1  # R04 (1/3) and R05 (1/3) below min_steps=2
    comp, pm, eids = matches[0]
    assert comp == "R02"
    assert pm.pattern_id == "bgl:fp:001"
    assert pm.steps_matched == 2
    assert eids == ["bgl:1", "bgl:2"]
