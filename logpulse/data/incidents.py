"""Ground-truth incidents from labelled alert lines. Person 1.

**Evaluation and failure-pattern mining only**: built from ``is_alert`` / ``alert_type`` (leaky columns).

* BGL: alert lines grouped per rack; a new incident starts when the gap to the previous alert on the same
  rack is more than ``INCIDENT_GAP["bgl"]``.
* OpenStack: one incident per labelled VM instance (first to last line of that instance).
"""
from __future__ import annotations

import pandas as pd

from logpulse.config import INCIDENT_GAP
from logpulse.contracts import INCIDENT_COLUMNS

OPENSTACK_DEFAULT_COMPONENT = "nova-compute"


def _empty() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in INCIDENT_COLUMNS}).astype(
        {"start_ts": "datetime64[ns, UTC]", "end_ts": "datetime64[ns, UTC]", "alert_count": "int64"})


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["start_ts", "component"], kind="stable").reset_index(drop=True)
    df["alert_count"] = df["alert_count"].astype("int64")
    for col in ("start_ts", "end_ts"):
        df[col] = pd.to_datetime(df[col], utc=True).dt.as_unit("ns")
    return df[INCIDENT_COLUMNS]


def _bgl_incidents(alerts: pd.DataFrame) -> pd.DataFrame:
    gap = pd.Timedelta(INCIDENT_GAP["bgl"])
    a = alerts.sort_values(["component", "timestamp", "line_no"], kind="stable")
    new_rack = a["component"].ne(a["component"].shift())
    new_gap = a["timestamp"].diff() > gap
    a = a.assign(_inc=(new_rack | new_gap).cumsum())
    g = a.groupby("_inc", sort=False)
    out = pd.DataFrame({
        "component": g["component"].first(),
        "start_ts": g["timestamp"].min(),
        "end_ts": g["timestamp"].max(),
        "alert_count": g.size(),
        "alert_types": g["alert_type"].agg(lambda s: sorted(set(map(str, s)))),
        "first_event_id": g["event_id"].first(),
    })
    out["dataset"] = "bgl"
    out["incident_id"] = [f"gt:bgl:{c}:{t:%Y%m%dT%H%M}" for c, t in zip(out["component"], out["start_ts"])]
    return out


def _openstack_incidents(alerts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for instance_id, g in alerts.sort_values(["timestamp", "event_id"]).groupby("instance_id", sort=False):
        bad = g[g["level"].astype(str).isin(["WARNING", "ERROR", "FATAL"])]
        component = str(bad["component"].iloc[0]) if len(bad) else OPENSTACK_DEFAULT_COMPONENT
        rows.append({
            "incident_id": f"gt:openstack:{instance_id}",
            "dataset": "openstack",
            "component": component,
            "start_ts": g["timestamp"].iloc[0],
            "end_ts": g["timestamp"].iloc[-1],
            "alert_count": len(g),
            "alert_types": sorted(set(map(str, g["alert_type"]))),
            "first_event_id": g["event_id"].iloc[0],
        })
    return pd.DataFrame(rows)


def build_ground_truth_incidents(events: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Group alert lines into incidents (``INCIDENT_COLUMNS``), sorted by start time."""
    alerts = events[events["is_alert"].astype(bool)]
    if alerts.empty:
        return _empty()
    alerts = alerts.assign(component=alerts["component"].astype(str))
    out = _bgl_incidents(alerts) if dataset == "bgl" else _openstack_incidents(alerts)
    return _finish(out)
