"""Unit tests for Phase 7: EarlyWarning discovery."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from logpulse import config
from logpulse.agents.sentinel.early_warning import find_early_warnings
from logpulse.contracts import DetectorType, EarlyWarning, INCIDENT_COLUMNS, TEMPLATE_COLUMNS
from logpulse.data import store
from logpulse.io import load_models, save_models
from tests.sentinel.fixtures import make_toy_events, make_toy_metrics


def test_find_early_warnings_train_only_with_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc_dir = tmp_path / "data" / "processed"
    out_dir = tmp_path / "outputs"
    ds_dir = proc_dir / "sample" / "bgl"
    ds_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(config, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(config, "OUTPUT_DIR", out_dir)
    store.clear_cache()

    metrics = make_toy_metrics(dataset="bgl", days=4, spike_at=None)
    events = make_toy_events(dataset="bgl", n=2000)

    # Inject 4 corrected-error trends in train period (days 1-2) and 1 in test period (day 4)
    # Incidents occur 20 minutes after each trend start.
    train_trend_starts = [
        pd.Timestamp("2005-06-01 10:00", tz="UTC"),
        pd.Timestamp("2005-06-01 16:00", tz="UTC"),
        pd.Timestamp("2005-06-02 04:00", tz="UTC"),
        pd.Timestamp("2005-06-02 10:00", tz="UTC"),
    ]
    test_trend_start = pd.Timestamp("2005-06-03 18:00", tz="UTC")
    all_trend_starts = train_trend_starts + [test_trend_start]

    extra_events = []
    inc_rows = []
    for idx, t0 in enumerate(all_trend_starts):
        for w in range(3):
            w_ts = t0 + pd.Timedelta(minutes=5 * w)
            mask = (metrics["component"] == "R02") & (metrics["window_start"] == w_ts)
            metrics.loc[mask, "corrected_error_count"] = 8 + 4 * w
            extra_events.append(
                {
                    "event_id": f"bgl:ce:{idx}:{w}",
                    "dataset": "bgl",
                    "line_no": 50000 + idx * 10 + w,
                    "timestamp": w_ts + pd.Timedelta(minutes=1),
                    "component": "R02",
                    "location": "R02-M1-N0-C:J12-U11",
                    "source": "KERNEL",
                    "level": "INFO",
                    "raw_level": "INFO",
                    "template_id": "bgl_T1",
                    "template": "instruction cache parity error corrected",
                    "message": "instruction cache parity error corrected",
                    "request_id": None,
                    "instance_id": None,
                    "latency_s": float("nan"),
                    "status_code": float("nan"),
                    "duration_s": float("nan"),
                    "is_alert": False,
                    "alert_type": None,
                }
            )
        inc_start = t0 + pd.Timedelta(minutes=20)
        inc_rows.append(
            {
                "incident_id": f"gt:bgl:R02:{idx}",
                "dataset": "bgl",
                "component": "R02",
                "start_ts": inc_start,
                "end_ts": inc_start + pd.Timedelta(minutes=5),
                "alert_count": 5,
                "alert_types": ["KERNDTLB"],
                "first_event_id": f"bgl:inc:{idx}",
            }
        )

    events = pd.concat([events, pd.DataFrame(extra_events)], ignore_index=True).sort_values("timestamp")
    incidents = pd.DataFrame(inc_rows, columns=INCIDENT_COLUMNS)

    tpl_rows = [
        {
            "template_id": str(tid),
            "dataset": "bgl",
            "template": str(grp["template"].iloc[0]),
            "count": int(len(grp)),
            "first_seen": grp["timestamp"].min(),
            "last_seen": grp["timestamp"].max(),
            "dominant_level": str(grp["level"].mode().iloc[0]),
        }
        for tid, grp in events.groupby("template_id")
    ]
    templates = pd.DataFrame(tpl_rows, columns=TEMPLATE_COLUMNS)

    train_end = pd.Timestamp("2005-06-03 00:00", tz="UTC")
    split = {
        "dataset": "bgl",
        "source": "sample",
        "start": metrics["window_start"].min().isoformat(),
        "train_end": train_end.isoformat(),
        "end": (metrics["window_start"].max() + pd.Timedelta("5min")).isoformat(),
    }

    events.to_parquet(ds_dir / "events.parquet", index=False)
    metrics.to_parquet(ds_dir / "metrics.parquet", index=False)
    templates.to_parquet(ds_dir / "templates.parquet", index=False)
    incidents.to_parquet(ds_dir / "incidents.parquet", index=False)
    (ds_dir / "split.json").write_text(json.dumps(split), encoding="utf-8")

    warnings = find_early_warnings("bgl", "sample", lookback_minutes=60, min_support=3)
    assert len(warnings) >= 1
    ce_warn = next(w for w in warnings if w.detector == DetectorType.CORRECTED_ERROR_TREND)
    assert ce_warn.support == 4  # excludes test-period incident
    assert ce_warn.precision == pytest.approx(1.0)
    assert ce_warn.median_lead_minutes == pytest.approx(20.0)
    assert 2 <= len(ce_warn.examples) <= 3

    out_path = save_models(config.output_path("bgl", "sample", "early_warnings.json"), warnings)
    reloaded = load_models(out_path, EarlyWarning)
    assert reloaded[0].signal_id == warnings[0].signal_id
