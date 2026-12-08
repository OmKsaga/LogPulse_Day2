"""Initial state for monitoring and question-answering workflows."""
from datetime import datetime, timezone
from typing import Literal

from logpulse.config import DATASETS, LOOKBACK_MINUTES, SOURCES
from logpulse.contracts import PipelineState as PipelineState


def initial_state(
    dataset: str, source: str, start: datetime, end: datetime,
    mode: Literal["monitor", "qa"] = "monitor", question: str | None = None,
) -> PipelineState:
    if dataset not in DATASETS or source not in SOURCES:
        raise ValueError(f"Unsupported dataset/source: {dataset}/{source}")
    if start.utcoffset() is None or end.utcoffset() is None or start >= end:
        raise ValueError("Expected timezone-aware timestamps with start before end")
    return PipelineState(
        mode=mode, dataset=dataset, source=source, window_start=start.astimezone(timezone.utc),
        window_end=end.astimezone(timezone.utc), lookback_minutes=LOOKBACK_MINUTES[dataset],
        anomalies=[], trials=[], confirmed=[], needs_evidence=[], incidents=[],
        predictions=[], recommendations=[], question=question, answer=None,
        retry_count=0, route_log=[], errors=[], evidence_graphs=[], context={},
    )
