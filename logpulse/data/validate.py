"""Schema and sanity checks for the processed tables. Person 1, Phase 8.

Each validator returns a list of problems; an empty list means OK.

    python -m logpulse.data.validate                 # all datasets and sources that are built
    python -m logpulse.data.validate --dataset bgl --source full
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from logpulse import config
from logpulse.config import DATASETS, SOURCES
from logpulse.contracts import EVENT_COLUMNS, INCIDENT_COLUMNS, METRIC_COLUMNS, TEMPLATE_COLUMNS
from logpulse.data import store
from logpulse.data.levels import LEVELS

UTC_NS = "datetime64[ns, UTC]"


def _columns(df: pd.DataFrame, expected: list[str], name: str) -> list[str]:
    if list(df.columns) == expected:
        return []
    missing = [c for c in expected if c not in df.columns]
    extra = [c for c in df.columns if c not in expected]
    return [f"{name}: columns differ (missing {missing}, extra {extra}, order matters)"]


def _utc(df: pd.DataFrame, col: str, name: str) -> list[str]:
    if col in df.columns and str(df[col].dtype) != UTC_NS:
        return [f"{name}: {col} dtype is {df[col].dtype}, expected {UTC_NS}"]
    return []


def validate_events(df: pd.DataFrame) -> list[str]:
    problems = _columns(df, EVENT_COLUMNS, "events")
    if problems:
        return problems
    problems += _utc(df, "timestamp", "events")
    for col in ("event_id", "template_id", "timestamp", "component", "level"):
        n = int(df[col].isna().sum())
        if n:
            problems.append(f"events: {n} null {col}")
    if not df["event_id"].is_unique:
        problems.append(f"events: {int(df['event_id'].duplicated().sum())} duplicate event_id")
    if not df["timestamp"].is_monotonic_increasing:
        problems.append("events: not sorted by timestamp")
    bad_levels = set(df["level"].astype(str)) - set(LEVELS)
    if bad_levels:
        problems.append(f"events: unknown levels {sorted(bad_levels)}")
    if len(df["dataset"].astype(str).unique()) > 1:
        problems.append("events: more than one dataset")
    alert = df["is_alert"].astype(bool)
    if df.loc[alert, "alert_type"].isna().any() or df.loc[~alert, "alert_type"].notna().any():
        problems.append("events: alert_type must be set exactly on is_alert rows")
    return problems


def validate_metrics(df: pd.DataFrame) -> list[str]:
    problems = _columns(df, METRIC_COLUMNS, "metrics")
    if problems:
        return problems
    problems += _utc(df, "window_start", "metrics")
    if not df["error_rate"].between(0, 1).all():
        problems.append("metrics: error_rate outside [0, 1]")
    counts = [c for c in METRIC_COLUMNS if c.endswith("_count") or c == "unique_templates"]
    if (df[counts] < 0).any().any():
        problems.append("metrics: negative counts")
    if df.duplicated(["window_start", "component"]).any():
        problems.append("metrics: duplicate (window_start, component) rows")
    levels = df["info_count"] + df["warning_count"] + df["error_count"] + df["fatal_count"]
    if (levels != df["event_count"]).any():
        problems.append("metrics: level counts do not add up to event_count")
    if not df["window_start"].is_monotonic_increasing:
        problems.append("metrics: not sorted by window_start")
    return problems


def validate_templates(df: pd.DataFrame) -> list[str]:
    problems = _columns(df, TEMPLATE_COLUMNS, "templates")
    if problems:
        return problems
    problems += _utc(df, "first_seen", "templates") + _utc(df, "last_seen", "templates")
    if not df["template_id"].is_unique:
        problems.append("templates: duplicate template_id")
    if (df["first_seen"] > df["last_seen"]).any():
        problems.append("templates: first_seen after last_seen")
    return problems


def validate_incidents(df: pd.DataFrame) -> list[str]:
    problems = _columns(df, INCIDENT_COLUMNS, "incidents")
    if problems:
        return problems
    problems += _utc(df, "start_ts", "incidents") + _utc(df, "end_ts", "incidents")
    if not df["incident_id"].is_unique:
        problems.append("incidents: duplicate incident_id")
    if (df["start_ts"] > df["end_ts"]).any():
        problems.append("incidents: start_ts after end_ts")
    return problems


def validate_build(dataset: str, source: str) -> list[str]:
    """All tables of one build, plus cross-table consistency."""
    ev = store.load_events(dataset, source)
    m = store.load_metrics(dataset, source)
    t = store.load_templates(dataset, source)
    inc = store.load_incidents(dataset, source)
    split = store.load_split(dataset, source)
    problems = validate_events(ev) + validate_metrics(m) + validate_templates(t) + validate_incidents(inc)
    if problems:
        return problems
    n_alert = int(ev["is_alert"].sum())
    if int(m["event_count"].sum()) != len(ev):
        problems.append("cross: metrics event_count total != number of events")
    if int(m["alert_count"].sum()) != n_alert:
        problems.append("cross: metrics alert_count total != alert lines")
    if int(t["count"].sum()) != len(ev):
        problems.append("cross: template counts != number of events")
    if set(ev["template_id"].astype(str)) != set(t["template_id"]):
        problems.append("cross: event template_ids differ from templates table")
    if int(inc["alert_count"].sum()) != n_alert:
        problems.append("cross: incident alert_count total != alert lines")
    if not (pd.Timestamp(split["start"]) <= pd.Timestamp(split["train_end"]) <= pd.Timestamp(split["end"])):
        problems.append("cross: split times out of order")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate processed builds.")
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    parser.add_argument("--source", choices=[*SOURCES, "all"], default="all")
    args = parser.parse_args()
    failed = False
    for source in (SOURCES if args.source == "all" else (args.source,)):
        for dataset in (DATASETS if args.dataset == "all" else (args.dataset,)):
            if not config.processed_path(dataset, source, "events.parquet").exists():
                print(f"[{dataset}/{source}] not built, skipped")
                continue
            problems = validate_build(dataset, source)
            failed |= bool(problems)
            print(f"[{dataset}/{source}] " + ("OK" if not problems else "PROBLEMS:\n  - " + "\n  - ".join(problems)))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
