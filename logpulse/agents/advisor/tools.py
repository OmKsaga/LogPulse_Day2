"""Read-only access to agent artifacts and Person 1's data store."""
from __future__ import annotations

import json
from datetime import datetime
from importlib import import_module
from typing import TypeVar

from pydantic import BaseModel

from logpulse.config import DATASETS, SOURCES, output_path
from logpulse.contracts import (
    LEAKY_COLUMNS, Anomaly, ComponentHealth, CorrelatedIncident, EarlyWarning, EvidenceRef,
    FailurePattern, Prediction, Recommendation, Scorecard, TrialResult, Verdict,
)
from logpulse.io import load_json, load_models
from logpulse.llm.redact import redact_evidence

Model = TypeVar("Model", bound=BaseModel)


def _artifact(dataset: str, source: str, filename: str, model: type[Model]) -> list[Model]:
    if dataset not in DATASETS or source not in SOURCES:
        raise ValueError(f"Unsupported dataset/source: {dataset}/{source}")
    return load_models(output_path(dataset, source, filename), model)


def _data_store():
    try:
        return import_module("logpulse.data.store")
    except ModuleNotFoundError as exc:
        if exc.name != "logpulse.data.store":
            raise
        raise RuntimeError("LogPulse data store is unavailable until Person 1 is integrated.") from exc


def get_anomalies(
    dataset: str, source: str, component: str | None = None,
    start: datetime | None = None, end: datetime | None = None,
) -> list[Anomaly]:
    if start is not None and end is not None and start >= end:
        raise ValueError("Expected start before end")
    return [
        anomaly for anomaly in _artifact(dataset, source, "anomalies.json", Anomaly)
        if (component is None or anomaly.component == component)
        and (start is None or anomaly.window_end > start)
        and (end is None or anomaly.window_start < end)
    ]


def get_trials(dataset: str, source: str, verdict: Verdict | None = None) -> list[TrialResult]:
    return [
        trial for trial in _artifact(dataset, source, "trials.json", TrialResult)
        if verdict is None or trial.verdict == verdict
    ]


def get_early_warnings(dataset: str, source: str) -> list[EarlyWarning]:
    return _artifact(dataset, source, "early_warnings.json", EarlyWarning)


def get_incidents(dataset: str, source: str) -> list[CorrelatedIncident]:
    return _artifact(dataset, source, "incidents.json", CorrelatedIncident)


def get_predictions(dataset: str, source: str) -> list[Prediction]:
    return _artifact(dataset, source, "predictions.json", Prediction)


def get_health(dataset: str, source: str) -> list[ComponentHealth]:
    return _artifact(dataset, source, "health.json", ComponentHealth)


def get_recommendations(dataset: str, source: str) -> list[Recommendation]:
    return _artifact(dataset, source, "recommendations.json", Recommendation)


def get_failure_patterns(dataset: str, source: str) -> list[FailurePattern]:
    return _artifact(dataset, source, "failure_patterns.json", FailurePattern)


def get_scorecard(dataset: str, source: str) -> Scorecard | None:
    if dataset not in DATASETS or source not in SOURCES:
        raise ValueError(f"Unsupported dataset/source: {dataset}/{source}")
    try:
        return Scorecard.model_validate(load_json(output_path(dataset, source, "scorecard.json")))
    except FileNotFoundError:
        return None


def get_events(event_ids: list[str], source: str) -> list[EvidenceRef]:
    if source not in SOURCES:
        raise ValueError(f"Unsupported source: {source}")
    if not event_ids:
        return []
    store = _data_store()
    return redact_evidence(store.to_evidence(store.get_events_by_ids(event_ids, source)))


def get_component_metrics(
    dataset: str, source: str, component: str, start: datetime | None, end: datetime | None,
) -> list[dict]:
    if dataset not in DATASETS or source not in SOURCES:
        raise ValueError(f"Unsupported dataset/source: {dataset}/{source}")
    metrics = _data_store().load_metrics(dataset, source, start=start, end=end, components=[component])
    public = metrics.drop(columns=list(LEAKY_COLUMNS), errors="ignore")
    return json.loads(public.to_json(orient="records", date_format="iso"))
