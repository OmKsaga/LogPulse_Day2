"""chaos.inject_precursor and run_chaos_test with a fake forecaster (no Person 2 code, no data files)."""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from logpulse import config
from logpulse.contracts import Prediction, RiskLevel
from logpulse.data import chaos, store
from tests.data.conftest import make_events
from tests.data.test_evaluate import at, incidents


def events_with_templates():
    ev = make_events([
        {"ts": "2005-11-27 11:00:00", "component": "R01", "message": "a"},
        {"ts": "2005-11-27 11:01:00", "component": "R02", "message": "b"},
        {"ts": "2005-11-27 11:02:00", "component": "R01", "message": "c"},
    ])
    return ev.assign(template_id=["T1", "T2", "T3"], template=["a", "b", "c"])


def test_inject_precursor_copies_real_lines_in_order():
    ev = events_with_templates()
    out = chaos.inject_precursor(ev, ["T1", "T2", "T3"], at(0), "R09", spacing_minutes=5, dataset="bgl")
    planted = out[out["event_id"].str.contains(":chaos:")]
    assert list(planted["event_id"]) == ["bgl:chaos:0", "bgl:chaos:1", "bgl:chaos:2"]
    assert set(planted["component"]) == {"R09"} and not planted["is_alert"].any()
    assert list(planted["template_id"]) == ["T1", "T2", "T3"]
    assert list(planted["message"]) == ["a", "b", "c"]                       # real text of each template
    ts = pd.to_datetime(planted["timestamp"], utc=True)
    assert list(ts) == [pd.Timestamp(at(-15)), pd.Timestamp(at(-10)), pd.Timestamp(at(-5))]
    assert len(out) == len(ev) + 3 and out["timestamp"].is_monotonic_increasing


def test_unknown_template_is_skipped():
    out = chaos.inject_precursor(events_with_templates(), ["T1", "NOPE"], at(0), "R09", dataset="bgl")
    assert out["event_id"].str.contains(":chaos:").sum() == 1


@pytest.fixture
def toy(monkeypatch, tmp_path):
    ev = events_with_templates()
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(store, "load_split", lambda ds, src="sample": {
        "train_end": at(-24 * 60).isoformat(), "end": at(24 * 60).isoformat()})
    monkeypatch.setattr(store, "load_incidents", lambda ds, src="sample": incidents([("R01", 0, 5)]))

    def load_events(ds, src="sample", start=None, end=None, components=None):
        return ev.copy()
    monkeypatch.setattr(store, "load_events", load_events)
    return ev


def fake_predict(dataset, source, as_of, confirmed):
    """Flags a component HIGH when the T1 -> T3 precursor is in its recent events (as Person 2's matcher would)."""
    ev = store.load_events(dataset, source, start=as_of - pd.Timedelta(minutes=60), end=as_of)
    preds = []
    for comp, g in ev.groupby(ev["component"].astype(str)):
        if {"T1", "T3"} <= set(g["template_id"].astype(str)) and ":chaos:" in " ".join(g["event_id"]):
            preds.append(Prediction(prediction_id=f"p:{comp}", dataset=dataset, component=comp, as_of=as_of,
                                    risk_score=0.8, risk_level=RiskLevel.HIGH, explanation="fake"))
    return preds


def test_run_chaos_test_catches_planted_pattern(toy):
    pats = [SimpleNamespace(pattern_id="fp:1", steps=["T1", "T3"]), SimpleNamespace(pattern_id="fp:2", steps=["T2"])]
    r = chaos.run_chaos_test("bgl", "sample", n=2, seed=1, patterns=pats, predict_fn=fake_predict)
    assert r["injected"] == 2 and r["caught"] == 1 and r["control_flagged"] == 0
    first = r["trials"][0]
    assert first["pattern_id"] == "fp:1" and first["caught"] and first["control_risk"] == 0.0
    assert not r["trials"][1]["caught"]
    assert store.load_events("bgl", "sample")["event_id"].str.contains(":chaos:").sum() == 0   # patch removed
    assert (config.OUTPUT_DIR / "sample" / "bgl" / "chaos.json").exists()


def test_quiet_moment_avoids_incidents(toy):
    import random
    inc = incidents([("R01", m, 1) for m in range(-1440, 1440, 30)])        # R01 busy all the time
    got = chaos._quiet_moment(random.Random(0), ["R01", "R02"], inc, pd.Timestamp(at(-600)), pd.Timestamp(at(600)),
                              pd.Timedelta(minutes=60), pd.Timedelta(minutes=60))
    assert got is not None and got[0] == "R02"


def test_skips_without_patterns(toy):
    r = chaos.run_chaos_test("bgl", "sample", patterns=[], predict_fn=fake_predict)
    assert r["injected"] == 0 and "no failure_patterns.json" in r["notes"][0]
