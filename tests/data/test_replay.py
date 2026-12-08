"""replay.iter_windows and run_replay with a stubbed monitoring graph (no data files, no LLM)."""
from __future__ import annotations

import os
from datetime import timedelta

import pytest

from logpulse import config
from logpulse.contracts import Prediction, RiskLevel, Verdict
from logpulse.data import replay
from logpulse.data.day2_contracts import DemoScenario
from logpulse.io import load_json, save_json
from tests.data.test_evaluate import anomaly, at, trial


def test_iter_windows_step_count_and_boundaries():
    wins = list(replay.iter_windows("bgl", "sample", at(0), at(30), step="5min"))
    assert len(wins) == 6                                       # as_of = 5, 10, ..., 30
    assert wins[0] == (at(5) - timedelta(minutes=config.LOOKBACK_MINUTES["bgl"]), at(5))
    assert wins[-1][1] == at(30)
    assert all(b - a == timedelta(minutes=config.LOOKBACK_MINUTES["bgl"]) for a, b in wins)


def test_iter_windows_default_step():
    wins = list(replay.iter_windows("openstack", "sample", at(0), at(3)))   # REPLAY_STEP openstack = 1min
    assert [w[1] for w in wins] == [at(1), at(2), at(3)]


class StubGraph:
    """Pretends to be the monitoring graph: R03 spike dismissed early, then a growing forecast on R03."""

    def __init__(self):
        self.calls = []
        self.llm_modes = []

    def invoke(self, state):
        as_of = state["window_end"]
        self.calls.append((state["window_start"], as_of))
        self.llm_modes.append(os.environ.get("LOGPULSE_LLM_MODE"))
        minute = (as_of - at(0)).total_seconds() / 60          # incident starts at minute 60
        a = anomaly("R03", minute - 5)
        other = anomaly("R09", minute - 5, 1)
        out = {"anomalies": [a, other], "trials": [], "predictions": []}
        if minute <= 20:
            out["trials"] = [trial(a, Verdict.DISMISSED), trial(other, Verdict.CONFIRMED)]
        else:
            out["trials"] = [trial(a, Verdict.CONFIRMED)]
            risk = min(0.9, (minute - 10) / 50)
            level = RiskLevel.HIGH if risk >= 0.66 else RiskLevel.MEDIUM if risk >= 0.33 else RiskLevel.LOW
            out["predictions"] = [Prediction(
                prediction_id=f"p{minute}", dataset="bgl", component="R03", as_of=as_of, risk_score=risk,
                risk_level=level, ttf_minutes=60 - minute, ttf_lower_minutes=max(0, 50 - minute),
                ttf_upper_minutes=70 - minute, explanation="stub")]
        return out


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "live")
    scen = DemoScenario(dataset="bgl", source="sample", incident_id="gt:bgl:R03:0", component="R03",
                        incident_start=at(60), replay_start=at(0), replay_end=at(70), reason="test")
    save_json(tmp_path / "sample" / "bgl" / "demo_scenario.json", scen.model_dump(mode="json"))
    return tmp_path / "sample" / "bgl"


def test_run_replay_frames(scenario):
    g = StubGraph()
    frames = replay.run_replay("bgl", "sample", step="10min", graph_factory=lambda: g)
    assert [f.minutes_to_incident for f in frames] == [-50, -40, -30, -20, -10, 0, 10]
    assert all(a.as_of < b.as_of for a, b in zip(frames, frames[1:]))
    assert [f.incident_started for f in frames] == [False] * 5 + [True] * 2
    # windows end at as_of and span the lookback
    assert g.calls[0] == (at(10) - timedelta(minutes=60), at(10))
    # only the incident component's anomalies are counted
    assert frames[0].anomaly_ids == [frames[0].dismissed_ids[0]] and frames[0].confirmed_ids == []
    assert "dismissed by the Skeptic" in frames[0].headline
    # first MEDIUM forecast on R03 is at minute 30 (risk 0.4) -> T-30 -> predicted 30 minutes early
    assert frames[2].risk_level == RiskLevel.MEDIUM and frames[2].headline.startswith("T-30: R03 risk 40% (MEDIUM)")
    assert frames[5].headline == "T+0: incident started on R03 — predicted 30 minutes early"
    assert frames[-1].top_component == "R03" and frames[-1].top_risk == pytest.approx(0.9)
    assert len(load_json(scenario / "replay.json")) == 7
    assert not (scenario / "anomalies.json").exists()            # live outputs untouched


def test_llm_off_during_replay_and_restored(scenario):
    g = StubGraph()
    replay.run_replay("bgl", "sample", step="30min", graph_factory=lambda: g)
    assert set(g.llm_modes) == {"off"}
    assert os.environ["LOGPULSE_LLM_MODE"] == "live"


def test_no_forecast_before_incident(scenario):
    class Quiet(StubGraph):
        def invoke(self, state):
            super().invoke(state)
            return {"anomalies": [], "trials": [], "predictions": []}
    frames = replay.run_replay("bgl", "sample", step="30min", graph_factory=Quiet)
    assert frames[-1].headline.endswith("no forecast before it started")
    assert frames[0].headline.endswith("forecast clear") and frames[0].top_risk == 0.0
