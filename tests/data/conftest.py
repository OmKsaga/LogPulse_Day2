"""Shared helpers for data-layer tests: small, hand-made event frames."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from logpulse import config
from logpulse.data import store
from logpulse.data.bgl_parser import PARSED_COLUMNS
from logpulse.data.incidents import build_ground_truth_incidents
from logpulse.data.metrics import build_window_metrics
from logpulse.data.split import compute_split
from logpulse.data.templates import assign_templates

_DEFAULTS = {
    "component": "R00", "location": "R00-M0", "source": "KERNEL", "level": "INFO", "raw_level": "INFO",
    "message": "instruction cache parity error corrected", "request_id": None, "instance_id": None,
    "latency_s": np.nan, "status_code": np.nan, "duration_s": np.nan, "is_alert": False, "alert_type": None,
}


def make_events(rows: list[dict], dataset: str = "bgl") -> pd.DataFrame:
    """Events without template columns. Each row needs ``ts`` (UTC string); other fields default."""
    records = []
    for i, r in enumerate(rows, start=1):
        rec = {**_DEFAULTS, **{k: v for k, v in r.items() if k != "ts"}}
        rec.update(event_id=f"{dataset}:{i}", dataset=dataset, line_no=i, timestamp=pd.Timestamp(r["ts"], tz="UTC"))
        records.append(rec)
    df = pd.DataFrame(records, columns=PARSED_COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.as_unit("ns")
    for col in ("latency_s", "status_code", "duration_s"):
        df[col] = df[col].astype("float64")
    df["is_alert"] = df["is_alert"].astype(bool)
    return df.sort_values(["timestamp", "line_no"]).reset_index(drop=True)


@pytest.fixture
def events_factory():
    return make_events


@pytest.fixture
def processed(tmp_path, monkeypatch):
    """A tiny BGL 'sample' build written to a temp processed dir."""
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    store.clear_cache()
    rows = [
        {"ts": "2005-06-01 00:00:00", "component": "R00"},
        {"ts": "2005-06-01 00:06:00", "component": "R01", "message": "x" * 500},
        {"ts": "2005-06-01 00:12:00", "component": "R00", "level": "FATAL", "message": "data TLB error interrupt",
         "is_alert": True, "alert_type": "KERNDTLB"},
        {"ts": "2005-06-01 00:20:00", "component": "R02"},
    ]
    events, templates = assign_templates(make_events(rows), "bgl")
    out = tmp_path / "sample" / "bgl"
    out.mkdir(parents=True)
    events.to_parquet(out / "events.parquet", index=False)
    templates.to_parquet(out / "templates.parquet", index=False)
    build_window_metrics(events, "bgl").to_parquet(out / "metrics.parquet", index=False)
    build_ground_truth_incidents(events, "bgl").to_parquet(out / "incidents.parquet", index=False)
    compute_split(events, "bgl", "sample")
    yield events
    store.clear_cache()
