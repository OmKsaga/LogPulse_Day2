"""Per-component, per-window metrics derived from events. Person 1, Phase 5.

One row per (``window_start``, ``component``) over the **full** window range: windows with no events get
zero counts, so detectors see quiet periods too. Columns are exactly ``METRIC_COLUMNS``
(architecture §6.1). ``alert_count`` is ground truth only: never use it in detection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from logpulse.config import WINDOW_BY_DATASET
from logpulse.contracts import METRIC_COLUMNS

COUNT_COLUMNS = [
    "event_count", "info_count", "warning_count", "error_count", "fatal_count", "unique_templates",
    "new_template_count", "corrected_error_count", "http_4xx_count", "http_5xx_count", "alert_count",
]
P95_COLUMNS = ["latency_p95_s", "duration_p95_s"]


def is_corrected_error(messages: pd.Series) -> pd.Series:
    """BGL correctable hardware errors: message contains ``corrected`` or starts with ``CE sym``."""
    m = messages.astype("object").fillna("")
    return m.str.contains("corrected", regex=False) | m.str.startswith("CE sym")


def build_window_metrics(events: pd.DataFrame, dataset: str, window: str | None = None) -> pd.DataFrame:
    """Aggregate events into ``METRIC_COLUMNS`` per (window_start, component), zero-filled."""
    window = window or WINDOW_BY_DATASET[dataset]
    if events.empty:
        return pd.DataFrame(columns=METRIC_COLUMNS)

    ts = events["timestamp"]
    level = events["level"].astype(str)
    template = events["template_id"].astype(str)
    first_seen = ts.groupby(template).transform("min")
    status = events["status_code"]

    frame = pd.DataFrame({
        "window_start": ts.dt.floor(window),
        "component": events["component"].astype(str),
        "template_id": template,
        "info": (level == "INFO").to_numpy(),
        "warning": (level == "WARNING").to_numpy(),
        "error": (level == "ERROR").to_numpy(),
        "fatal": (level == "FATAL").to_numpy(),
        "corrected": is_corrected_error(events["message"]).to_numpy() if dataset == "bgl" else False,
        "http_4xx": status.between(400, 499).to_numpy(),
        "http_5xx": status.between(500, 599).to_numpy(),
        "alert": events["is_alert"].astype(bool).to_numpy(),
        "latency": events["latency_s"].to_numpy(),
        "duration": events["duration_s"].to_numpy(),
    })
    # a template is "new" in the window that contains its first occurrence
    frame["new_template"] = np.where(first_seen.dt.floor(window).to_numpy() == frame["window_start"].to_numpy(),
                                     frame["template_id"], None)

    g = frame.groupby(["window_start", "component"], sort=True, observed=True)
    agg = g.agg(
        event_count=("template_id", "size"),
        info_count=("info", "sum"),
        warning_count=("warning", "sum"),
        error_count=("error", "sum"),
        fatal_count=("fatal", "sum"),
        unique_templates=("template_id", "nunique"),
        new_template_count=("new_template", "nunique"),
        corrected_error_count=("corrected", "sum"),
        http_4xx_count=("http_4xx", "sum"),
        http_5xx_count=("http_5xx", "sum"),
        alert_count=("alert", "sum"),
    )
    if frame["latency"].notna().any():
        agg["latency_p95_s"] = g["latency"].quantile(0.95)
    else:
        agg["latency_p95_s"] = np.nan
    if frame["duration"].notna().any():
        agg["duration_p95_s"] = g["duration"].quantile(0.95)
    else:
        agg["duration_p95_s"] = np.nan

    # zero-fill: every component in every window of the full range
    windows = pd.date_range(frame["window_start"].min(), frame["window_start"].max(), freq=window)
    components = sorted(frame["component"].unique())
    full_index = pd.MultiIndex.from_product([windows, components], names=["window_start", "component"])
    agg = agg.reindex(full_index)
    agg[COUNT_COLUMNS] = agg[COUNT_COLUMNS].fillna(0).astype("int32")

    out = agg.reset_index()
    out["window_start"] = out["window_start"].dt.as_unit("ns")
    out["dataset"] = dataset
    bad = out["error_count"] + out["fatal_count"]
    out["error_rate"] = np.where(out["event_count"] > 0, bad / out["event_count"].clip(lower=1), 0.0)
    out["component"] = out["component"].astype("category")
    out["dataset"] = out["dataset"].astype("category")
    return out[METRIC_COLUMNS]
