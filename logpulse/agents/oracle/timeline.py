"""Unified chronological timeline builder for Oracle incidents (Person 3).

Combines confirmed Sentinel anomalies, selected log lines (capped at ``max_log_items``,
prioritizing cited evidence lines and ERROR/FATAL severity), and optional Oracle
predictions into a sorted ``list[TimelineEvent]``.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from logpulse.agents.skeptic.trial import _redact_text
from logpulse.contracts import Anomaly, Prediction, TimelineEvent

_LEVEL_PRIORITY: dict[str, int] = {
    "FATAL": 4,
    "CRITICAL": 4,
    "FAILURE": 4,
    "ERROR": 3,
    "SEVERE": 3,
    "WARNING": 2,
    "WARN": 2,
    "INFO": 1,
}

_KIND_ORDER: dict[str, int] = {
    "log": 0,
    "anomaly": 1,
    "prediction": 2,
    "incident": 3,
}

MAX_LABEL_LEN = 180


def _to_utc_datetime(value) -> datetime:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.to_pydatetime().astimezone(timezone.utc)


def _truncate(text: str, limit: int = MAX_LABEL_LEN) -> str:
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "…"


def _select_log_events(
    events: pd.DataFrame,
    cited_ids: set[str],
    max_log_items: int,
) -> list[TimelineEvent]:
    """Pick up to ``max_log_items`` high-signal log lines without touching leaky columns."""
    required = {"event_id", "timestamp", "component"}
    if events.empty or max_log_items <= 0 or not required.issubset(events.columns):
        return []

    dedup = events.dropna(subset=["event_id", "timestamp", "component"]).drop_duplicates(
        subset=["event_id"]
    )
    if dedup.empty:
        return []

    scored_rows: list[tuple[int, int, datetime, str, str, str, str]] = []
    has_level = "level" in dedup.columns
    has_message = "message" in dedup.columns
    has_template = "template" in dedup.columns

    for row in dedup.itertuples(index=False):
        eid = str(row.event_id)
        ts_dt = _to_utc_datetime(row.timestamp)
        comp = str(row.component)
        lvl = str(getattr(row, "level", "INFO") or "INFO").upper() if has_level else "INFO"
        raw_msg = ""
        if has_message and pd.notna(getattr(row, "message")):
            raw_msg = str(getattr(row, "message"))
        elif has_template and pd.notna(getattr(row, "template")):
            raw_msg = str(getattr(row, "template"))
        is_cited = 1 if eid in cited_ids else 0
        lvl_rank = _LEVEL_PRIORITY.get(lvl, 0)
        scored_rows.append((is_cited, lvl_rank, ts_dt, eid, comp, lvl, raw_msg))

    # Rank: cited evidence lines first, then highest severity, then earliest timestamp
    scored_rows.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
    chosen = scored_rows[:max_log_items]

    items: list[TimelineEvent] = []
    for _, _, ts_dt, eid, comp, lvl, raw_msg in chosen:
        safe_msg = _redact_text(raw_msg) if raw_msg else eid
        label = _truncate(f"[{lvl}] {safe_msg}")
        items.append(
            TimelineEvent(
                timestamp=ts_dt,
                component=comp,
                kind="log",
                ref_id=eid,
                label=label,
            )
        )
    return items


def build_timeline(
    anomalies: list[Anomaly],
    events: Optional[pd.DataFrame] = None,
    predictions: Optional[list[Prediction]] = None,
    max_log_items: int = 20,
) -> list[TimelineEvent]:
    """Build a chronologically sorted ``list[TimelineEvent]`` from anomalies, logs, and predictions."""
    timeline: list[TimelineEvent] = []
    cited_ids: set[str] = set()

    for anom in anomalies:
        for ref in anom.evidence:
            cited_ids.add(ref.event_id)
        summary = anom.summary.strip()
        prefix = f"[{anom.severity.value}] "
        text = summary if summary.startswith(prefix) else f"{prefix}{summary}"
        timeline.append(
            TimelineEvent(
                timestamp=_to_utc_datetime(anom.window_start),
                component=anom.component,
                kind="anomaly",
                ref_id=anom.anomaly_id,
                label=_truncate(text),
            )
        )

    if predictions:
        for pred in predictions:
            for ref in pred.evidence:
                cited_ids.add(ref.event_id)
            ttf_part = (
                f", TTF ~{pred.ttf_minutes:.0f}m" if pred.ttf_minutes is not None else ""
            )
            label = (
                f"[{pred.risk_level.value} risk {pred.risk_score:.0%}{ttf_part}] "
                f"{pred.explanation.strip()}"
            )
            timeline.append(
                TimelineEvent(
                    timestamp=_to_utc_datetime(pred.as_of),
                    component=pred.component,
                    kind="prediction",
                    ref_id=pred.prediction_id,
                    label=_truncate(label),
                )
            )

    if events is not None and not events.empty and max_log_items > 0:
        timeline.extend(_select_log_events(events, cited_ids, max_log_items))

    timeline.sort(
        key=lambda ev: (
            ev.timestamp,
            _KIND_ORDER.get(ev.kind, 99),
            ev.component,
            ev.ref_id,
        )
    )
    return timeline
