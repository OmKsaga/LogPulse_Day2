"""Phase 8 tests: full-pipeline label-leakage test and sentinel_summary.json verification."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from logpulse import config
from logpulse.agents.sentinel.agent import run_sentinel, sentinel_scan
from logpulse.contracts import Anomaly, INCIDENT_COLUMNS, LEAKY_COLUMNS, TEMPLATE_COLUMNS
from logpulse.data import store
from logpulse.io import load_json, load_models, save_models
from scripts.p2_summary import compute_sentinel_summary
from tests.sentinel.fixtures import make_toy_events, make_toy_metrics


def _build_dataset_dir(
    root: Path,
    dataset: str,
    drop_leaky: bool = False,
    invert_leaky: bool = False,
) -> dict:
    ds_dir = root / "sample" / dataset
    ds_dir.mkdir(parents=True, exist_ok=True)

    spike_at = "2005-06-02 10:00" if dataset == "bgl" else "2017-05-16 10:00"
    new_tpl_at = "2005-06-02 10:01" if dataset == "bgl" else "2017-05-16 10:00:10"

    metrics = make_toy_metrics(dataset=dataset, days=3, spike_at=spike_at)
    events = make_toy_events(dataset=dataset, n=2000, new_template_at=new_tpl_at)

    comp = "R02" if dataset == "bgl" else "nova-compute"
    spike_ts = pd.Timestamp(spike_at, tz="UTC")
    extra_events = pd.DataFrame(
        [
            {
                "event_id": f"{dataset}:leak_test:{i}",
                "dataset": dataset,
                "line_no": 9500 + i,
                "timestamp": spike_ts + pd.Timedelta(seconds=i * 5),
                "component": comp,
                "location": comp,
                "source": "KERNEL" if dataset == "bgl" else "nova.compute.manager",
                "level": "FATAL" if dataset == "bgl" else "ERROR",
                "raw_level": "FATAL" if dataset == "bgl" else "ERROR",
                "template_id": f"{dataset}_T4",
                "template": "spike template",
                "message": "critical failure burst",
                "request_id": None,
                "instance_id": "vm-spike" if dataset == "openstack" else None,
                "latency_s": float("nan"),
                "status_code": float("nan"),
                "duration_s": float("nan"),
                "is_alert": True,
                "alert_type": "injected",
            }
            for i in range(6)
        ]
    )
    events = pd.concat([events, extra_events], ignore_index=True).sort_values("timestamp")

    tpl_rows = [
        {
            "template_id": str(tid),
            "dataset": dataset,
            "template": str(grp["template"].iloc[0]),
            "count": int(len(grp)),
            "first_seen": grp["timestamp"].min(),
            "last_seen": grp["timestamp"].max(),
            "dominant_level": str(grp["level"].mode().iloc[0]),
        }
        for tid, grp in events.groupby("template_id")
    ]
    templates = pd.DataFrame(tpl_rows, columns=TEMPLATE_COLUMNS)

    incidents = pd.DataFrame(
        [
            {
                "incident_id": f"gt:{dataset}:{comp}:1",
                "dataset": dataset,
                "component": comp,
                "start_ts": spike_ts + pd.Timedelta(minutes=10),
                "end_ts": spike_ts + pd.Timedelta(minutes=15),
                "alert_count": 10,
                "alert_types": ["injected"],
                "first_event_id": f"{dataset}:leak_test:0",
            }
        ],
        columns=INCIDENT_COLUMNS,
    )

    if invert_leaky:
        events["is_alert"] = ~events["is_alert"]
        events["alert_type"] = events["is_alert"].map(lambda x: "FAKE_ALERT" if x else None)
        metrics["alert_count"] = 999
    if drop_leaky:
        events = events.drop(columns=[c for c in LEAKY_COLUMNS if c in events.columns])
        metrics = metrics.drop(columns=[c for c in LEAKY_COLUMNS if c in metrics.columns])

    start_ts = min(metrics["window_start"].min(), events["timestamp"].min())
    end_ts = max(metrics["window_start"].max(), events["timestamp"].max()) + pd.Timedelta("5min")
    train_end = (
        pd.Timestamp("2005-06-02 09:00", tz="UTC")
        if dataset == "bgl"
        else pd.Timestamp("2017-05-16 09:00", tz="UTC")
    )
    split = {
        "dataset": dataset,
        "source": "sample",
        "start": start_ts.isoformat(),
        "train_end": train_end.isoformat(),
        "end": end_ts.isoformat(),
    }

    events.to_parquet(ds_dir / "events.parquet", index=False)
    metrics.to_parquet(ds_dir / "metrics.parquet", index=False)
    templates.to_parquet(ds_dir / "templates.parquet", index=False)
    incidents.to_parquet(ds_dir / "incidents.parquet", index=False)
    (ds_dir / "split.json").write_text(json.dumps(split), encoding="utf-8")
    return split


@pytest.mark.parametrize("dataset", ["bgl", "openstack"])
def test_full_pipeline_no_label_leakage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: str,
) -> None:
    # 1. Normal dataset with LEAKY_COLUMNS
    proc_normal = tmp_path / "normal" / "processed"
    out_normal = tmp_path / "normal" / "outputs"
    split = _build_dataset_dir(proc_normal, dataset, drop_leaky=False, invert_leaky=False)

    monkeypatch.setattr(config, "PROCESSED_DIR", proc_normal)
    monkeypatch.setattr(config, "OUTPUT_DIR", out_normal)
    store.clear_cache()
    start = pd.Timestamp(split["train_end"]).to_pydatetime()
    end = pd.Timestamp(split["end"]).to_pydatetime()
    anoms_normal = sentinel_scan(dataset, "sample", start=start, end=end)

    # 2. Inverted LEAKY_COLUMNS
    proc_inv = tmp_path / "inverted" / "processed"
    out_inv = tmp_path / "inverted" / "outputs"
    _build_dataset_dir(proc_inv, dataset, drop_leaky=False, invert_leaky=True)

    monkeypatch.setattr(config, "PROCESSED_DIR", proc_inv)
    monkeypatch.setattr(config, "OUTPUT_DIR", out_inv)
    store.clear_cache()
    anoms_inv = sentinel_scan(dataset, "sample", start=start, end=end)

    # 3. Dropped LEAKY_COLUMNS
    proc_drop = tmp_path / "dropped" / "processed"
    out_drop = tmp_path / "dropped" / "outputs"
    _build_dataset_dir(proc_drop, dataset, drop_leaky=True, invert_leaky=False)

    monkeypatch.setattr(config, "PROCESSED_DIR", proc_drop)
    monkeypatch.setattr(config, "OUTPUT_DIR", out_drop)
    store.clear_cache()
    anoms_drop = sentinel_scan(dataset, "sample", start=start, end=end)

    assert len(anoms_normal) >= 1
    assert anoms_normal == anoms_inv
    assert anoms_normal == anoms_drop


def test_compute_sentinel_summary_writes_valid_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc_dir = tmp_path / "data" / "processed"
    out_dir = tmp_path / "outputs"
    split = _build_dataset_dir(proc_dir, "bgl")

    monkeypatch.setattr(config, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(config, "OUTPUT_DIR", out_dir)
    store.clear_cache()

    res = run_sentinel({"dataset": "bgl", "source": "sample"})
    assert "anomalies" in res and len(res["anomalies"]) >= 1
    out_anoms = save_models(config.output_path("bgl", "sample", "anomalies.json"), res["anomalies"])
    assert len(load_models(out_anoms, Anomaly)) == len(res["anomalies"])

    summary = compute_sentinel_summary("bgl", "sample")
    summary_file = config.output_path("bgl", "sample", "sentinel_summary.json")
    assert summary_file.exists()
    loaded = load_json(summary_file)
    assert loaded == summary
    assert summary["total_anomalies"] == len(res["anomalies"])
    assert summary["all_anomalies_have_evidence"] is True
    assert summary["test_incidents"] == 1
    assert summary["test_incidents_with_prior_anomaly"] == 1
    assert summary["pct_test_incidents_with_prior_anomaly"] == 100.0
    assert 10.0 <= summary["median_first_anomaly_lead_minutes"] <= 60.0
