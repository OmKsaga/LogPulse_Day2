"""Hour-of-day robust baselines (median + MAD) for Sentinel detectors."""
from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASELINE_METRICS = [
    "event_count",
    "error_count",
    "fatal_count",
    "error_rate",
    "corrected_error_count",
    "latency_p95_s",
    "duration_p95_s",
    "http_5xx_count",
    "new_template_count",
]

MIN_HOUR_SAMPLES = 5


@dataclass
class Baseline:
    dataset: str
    train_end: datetime
    stats: dict[tuple[str, str, int], tuple[float, float]] = field(default_factory=dict)
    global_stats: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)
    known_templates: set[str] = field(default_factory=set)


def _to_utc_datetime(ts: datetime | pd.Timestamp) -> datetime:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("UTC")
    else:
        parsed = parsed.tz_convert("UTC")
    return parsed.to_pydatetime()


def _median_and_mad(values: pd.Series) -> tuple[float, float] | None:
    arr = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if arr.size == 0:
        return None
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return med, mad


def fit_baseline(
    metrics: pd.DataFrame,
    train_end: datetime,
    templates: pd.DataFrame | None = None,
) -> Baseline:
    """Fit per-component, per-metric, per-hour median/MAD stats on rows before ``train_end``."""
    train_end_dt = _to_utc_datetime(train_end)
    train_end_ts = pd.Timestamp(train_end_dt)

    dataset = "unknown"
    if not metrics.empty and "dataset" in metrics.columns:
        dataset = str(metrics["dataset"].iloc[0])

    known_templates: set[str] = set()
    if templates is not None and not templates.empty:
        first_seen = pd.to_datetime(templates["first_seen"], utc=True)
        known_templates = set(
            templates.loc[first_seen < train_end_ts, "template_id"].dropna().astype(str)
        )

    stats: dict[tuple[str, str, int], tuple[float, float]] = {}
    global_stats: dict[tuple[str, str], tuple[float, float]] = {}

    if metrics.empty:
        return Baseline(
            dataset=dataset,
            train_end=train_end_dt,
            stats=stats,
            global_stats=global_stats,
            known_templates=known_templates,
        )

    ws = pd.to_datetime(metrics["window_start"], utc=True)
    train_df = metrics.loc[ws < train_end_ts].copy()
    if train_df.empty:
        return Baseline(
            dataset=dataset,
            train_end=train_end_dt,
            stats=stats,
            global_stats=global_stats,
            known_templates=known_templates,
        )

    train_df["_hour"] = pd.to_datetime(train_df["window_start"], utc=True).dt.hour
    available_metrics = [m for m in BASELINE_METRICS if m in train_df.columns]

    for component, comp_df in train_df.groupby("component", sort=False):
        comp_str = str(component)
        for metric in available_metrics:
            g_stat = _median_and_mad(comp_df[metric])
            if g_stat is None:
                continue
            global_stats[(comp_str, metric)] = g_stat

            for hour, hour_df in comp_df.groupby("_hour", sort=False):
                valid = pd.to_numeric(hour_df[metric], errors="coerce").dropna()
                if len(valid) < MIN_HOUR_SAMPLES:
                    continue
                h_stat = _median_and_mad(valid)
                if h_stat is not None:
                    stats[(comp_str, metric, int(hour))] = h_stat

    return Baseline(
        dataset=dataset,
        train_end=train_end_dt,
        stats=stats,
        global_stats=global_stats,
        known_templates=known_templates,
    )


def robust_z(value: float, median: float, mad: float) -> float:
    """Compute robust z-score ``(value - median) / (1.4826 * mad + 1e-6)``."""
    if math.isnan(value) or math.isnan(median) or math.isnan(mad):
        return 0.0
    return float((value - median) / (1.4826 * mad + 1e-6))


def expected(
    baseline: Baseline,
    component: str,
    metric: str,
    ts: datetime,
) -> tuple[float, float]:
    """Return ``(median, mad)`` for ``(component, metric)`` at ``ts.hour``, falling back to global."""
    ts_utc = _to_utc_datetime(ts) if ts.tzinfo is None else ts.astimezone(timezone.utc)
    hour_key = (component, metric, ts_utc.hour)
    if hour_key in baseline.stats:
        return baseline.stats[hour_key]
    global_key = (component, metric)
    if global_key in baseline.global_stats:
        return baseline.global_stats[global_key]
    return (0.0, 0.0)


def save_baseline(b: Baseline, path: Path) -> None:
    """Serialize a ``Baseline`` to ``path`` using pickle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(b, f)


def load_baseline(path: Path) -> Baseline:
    """Load a pickled ``Baseline`` from ``path``."""
    with path.open("rb") as f:
        loaded = pickle.load(f)
    if not isinstance(loaded, Baseline):
        raise TypeError(f"Expected Baseline object in {path}, got {type(loaded).__name__}")
    return loaded
