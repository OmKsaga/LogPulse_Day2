"""Day 2 (D0) models and settings that Person 1's code needs, until Person 4's D0 lands.

Person 4 owns ``logpulse/contracts.py`` and ``logpulse/config.py`` and adds ``DemoScenario``, ``ReplayFrame``,
``Scorecard``, ``PREDICTION_HORIZON_MINUTES`` and ``REPLAY_STEP`` there in Day 2 Phase 1. This module imports
them from there when they exist and otherwise defines identical copies (same fields as person4_plan_day2.md §1),
so Person 1 can build and test against the contract without editing Person 4's files. Once D0 is merged the
fallbacks are unused; import from here or from ``logpulse.contracts``, both give the same classes.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel

from logpulse import config
from logpulse.contracts import Prediction, RiskLevel

PREDICTION_HORIZON_MINUTES: dict[str, int] = getattr(config, "PREDICTION_HORIZON_MINUTES", {"bgl": 60, "openstack": 10})
REPLAY_STEP: dict[str, str] = getattr(config, "REPLAY_STEP", {"bgl": "5min", "openstack": "1min"})

try:
    from logpulse.contracts import DemoScenario, ReplayFrame, Scorecard  # type: ignore[attr-defined]
except ImportError:

    class ReplayFrame(BaseModel):  # type: ignore[no-redef]
        """Produced by P1 `replay.run_replay`: one step of the time-travel demo."""
        dataset: str
        incident_id: str
        as_of: datetime
        minutes_to_incident: float           # negative before the incident starts
        anomaly_ids: list[str] = []
        confirmed_ids: list[str] = []
        dismissed_ids: list[str] = []
        predictions: list[Prediction] = []
        top_component: Optional[str] = None
        top_risk: float = 0.0
        risk_level: RiskLevel = RiskLevel.LOW
        incident_started: bool = False
        headline: str

    class DemoScenario(BaseModel):  # type: ignore[no-redef]
        """Produced by P1 `replay.select_demo_incident`."""
        dataset: str
        source: str
        incident_id: str                     # ground-truth incident id from incidents.parquet
        component: str
        incident_start: datetime
        replay_start: datetime
        replay_end: datetime
        reason: str

    class Scorecard(BaseModel):  # type: ignore[no-redef]
        """Produced by P1 `evaluate.build_scorecard`."""
        dataset: str
        source: str
        incidents_in_test: int
        predictions: int
        precision: float
        recall: float
        median_lead_minutes: Optional[float] = None
        warned_share: float                  # incidents with >= 1 correct prior prediction
        baseline_median_lead_minutes: Optional[float] = None
        baseline_warned_share: Optional[float] = None
        false_alarms_sentinel_only: int
        false_alarms_after_skeptic: int
        false_alarm_reduction: float         # 1 - after / sentinel_only
        real_alerts_dismissed: int
        interval_coverage: Optional[float] = None
        chaos_injected: int = 0
        chaos_caught: int = 0
        notes: list[str] = []

__all__ = ["DemoScenario", "ReplayFrame", "Scorecard", "PREDICTION_HORIZON_MINUTES", "REPLAY_STEP"]
