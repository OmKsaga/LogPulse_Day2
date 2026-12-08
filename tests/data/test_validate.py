"""Tests for logpulse.data.validate: good builds pass, each kind of breakage is caught."""
from __future__ import annotations

import pandas as pd

from logpulse.data import store
from logpulse.data.validate import (
    validate_build,
    validate_events,
    validate_incidents,
    validate_metrics,
    validate_templates,
)


def test_good_build_passes(processed):
    assert validate_build("bgl", "sample") == []


def test_events_problems_are_caught(processed):
    ev = store.load_events("bgl", "sample")
    assert validate_events(ev) == []
    assert "columns differ" in validate_events(ev.drop(columns="template"))[0]

    dup = pd.concat([ev, ev.iloc[[0]]], ignore_index=True)
    assert any("duplicate event_id" in p for p in validate_events(dup))
    assert any("not sorted" in p for p in validate_events(dup))

    naive = ev.assign(timestamp=ev["timestamp"].dt.tz_localize(None))
    assert any("dtype" in p for p in validate_events(naive))

    nulls = ev.assign(template_id=ev["template_id"].astype(object).where(ev.index != 1, None))
    assert any("null template_id" in p for p in validate_events(nulls))

    assert any("unknown levels" in p for p in validate_events(ev.assign(level="SEVERE")))
    assert any("alert_type" in p for p in validate_events(ev.assign(alert_type="X")))


def test_metrics_problems_are_caught(processed):
    m = store.load_metrics("bgl", "sample")
    assert validate_metrics(m) == []
    assert any("error_rate" in p for p in validate_metrics(m.assign(error_rate=1.5)))
    assert any("negative" in p for p in validate_metrics(m.assign(event_count=-1)))
    assert any("add up" in p for p in validate_metrics(m.assign(info_count=m["info_count"] + 1)))
    assert any("duplicate" in p for p in validate_metrics(pd.concat([m, m.iloc[[0]]]).sort_values("window_start")))


def test_templates_and_incidents_problems_are_caught(processed):
    t = store.load_templates("bgl", "sample")
    assert validate_templates(t) == []
    assert any("first_seen" in p for p in validate_templates(t.assign(first_seen=t["last_seen"] + pd.Timedelta("1D"))))
    inc = store.load_incidents("bgl", "sample")
    assert validate_incidents(inc) == []
    assert any("duplicate" in p for p in validate_incidents(pd.concat([inc, inc])))
