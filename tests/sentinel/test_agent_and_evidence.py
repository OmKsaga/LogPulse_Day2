"""Unit and end-to-end tests for Phase 6: evidence attachment, sentinel_scan, run_sentinel."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from logpulse import config
from logpulse.agents.sentinel.agent import load_or_fit_models, run_sentinel, sentinel_scan
from logpulse.agents.sentinel.evidence import attach_evidence
from logpulse.contracts import Anomaly, DetectorType, Severity, TEMPLATE_COLUMNS
from logpulse.data import store
from logpulse.io import load_models, save_models
from tests.sentinel.fixtures import make_toy_events, make_toy_metrics


def test_attach_evidence_priority_order() -> None:
    ws = datetime(2005, 6, 2, 10, 0, tzinfo=timezone.utc)
    we = datetime(2005, 6, 2, 10, 5, tzinfo=timezone.utc)
    anom = Anomaly(
        anomaly_id="bgl:rate_spike:R02:20050602T1000",
        dataset="bgl",
        component="R02",
        detector=DetectorType.RATE_SPIKE,
        window_start=ws,
        window_end=we,
        metric_name="error_count",
        observed=10.0,
        expected=1.0,
        score=9.0,
        severity=Severity.CRITICAL,
        summary="R02 spike",
    )

    events = pd.DataFrame(
        [
            {"event_id": "bgl:1", "timestamp": pd.Timestamp("2005-06-02 10:01+00:00"), "component": "R02", "template_id": "T1", "level": "INFO", "message": "info msg"},
            {"event_id": "bgl:2", "timestamp": pd.Timestamp("2005-06-02 10:02+00:00"), "component": "R02", "template_id": "T2", "level": "WARNING", "message": "warn msg"},
            {"event_id": "bgl:3", "timestamp": pd.Timestamp("2005-06-02 10:03+00:00"), "component": "R02", "template_id": "T3", "level": "ERROR", "message": "err msg"},
            {"event_id": "bgl:4", "timestamp": pd.Timestamp("2005-06-02 10:04+00:00"), "component": "R02", "template_id": "T4", "level": "FATAL", "message": "fatal msg"},
            {"event_id": "bgl:5", "timestamp": pd.Timestamp("2005-06-02 10:04+00:00"), "component": "R04", "template_id": "T4", "level": "FATAL", "message": "other rack"},
        ]
    )

    enriched = attach_evidence(anom, events, k=3)
    assert [e.event_id for e in enriched.evidence] == ["bgl:4", "bgl:3", "bgl:2"]


def _write_processed_toy_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: str,
) -> dict:
    proc_dir = tmp_path / "data" / "processed"
    out_dir = tmp_path / "outputs"
    ds_dir = proc_dir / "sample" / dataset
    ds_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(config, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(config, "OUTPUT_DIR", out_dir)
    store.clear_cache()

    spike_at = "2005-06-02 10:00" if dataset == "bgl" else "2017-05-16 10:00"
    new_tpl_at = "2005-06-02 10:01" if dataset == "bgl" else "2017-05-16 10:00:10"

    metrics = make_toy_metrics(dataset=dataset, days=3, spike_at=spike_at)
    events = make_toy_events(dataset=dataset, n=2000, new_template_at=new_tpl_at)

    # Align a few spike events right into the spike window so evidence is present
    comp = "R02" if dataset == "bgl" else "nova-compute"
    spike_ts = pd.Timestamp(spike_at, tz="UTC")
    extra_events = pd.DataFrame(
        [
            {
                "event_id": f"{dataset}:spike:{i}",
                "dataset": dataset,
                "line_no": 9000 + i,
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

    # Templates table built from events (preserving known vs new template first_seen)
    tpl_rows = []
    for tid, grp in events.groupby("template_id"):
        tpl_rows.append(
            {
                "template_id": str(tid),
                "dataset": dataset,
                "template": str(grp["template"].iloc[0]),
                "count": int(len(grp)),
                "first_seen": grp["timestamp"].min(),
                "last_seen": grp["timestamp"].max(),
                "dominant_level": str(grp["level"].mode().iloc[0]),
            }
        )
    templates = pd.DataFrame(tpl_rows, columns=TEMPLATE_COLUMNS)

    start_ts = min(metrics["window_start"].min(), events["timestamp"].min())
    end_ts = max(metrics["window_start"].max(), events["timestamp"].max()) + pd.Timedelta("5min")
    train_end = pd.Timestamp("2005-06-02 09:00", tz="UTC") if dataset == "bgl" else pd.Timestamp("2017-05-16 09:00", tz="UTC")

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
    (ds_dir / "split.json").write_text(json.dumps(split), encoding="utf-8")
    return split


@pytest.mark.parametrize("dataset", ["bgl", "openstack"])
def test_sentinel_scan_run_node_and_save_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: str,
) -> None:
    split = _write_processed_toy_dataset(tmp_path, monkeypatch, dataset)

    baseline, ngram = load_or_fit_models(dataset, "sample")
    assert config.output_path(dataset, "sample", "baseline.pkl").exists()
    assert config.output_path(dataset, "sample", "ngram.pkl").exists()
    # Second call loads from cache
    baseline2, ngram2 = load_or_fit_models(dataset, "sample")
    assert baseline2.dataset == baseline.dataset
    assert ngram2.threshold == pytest.approx(ngram.threshold)

    start = pd.Timestamp(split["train_end"]).to_pydatetime()
    end = pd.Timestamp(split["end"]).to_pydatetime()
    anomalies = sentinel_scan(dataset, "sample", start=start, end=end)

    assert len(anomalies) >= 1
    # Every anomaly in the spike window should carry real EvidenceRef items
    spike_ws = datetime(2005, 6, 2, 10, 0, tzinfo=timezone.utc) if dataset == "bgl" else datetime(2017, 5, 16, 10, 0, tzinfo=timezone.utc)
    spike_anoms = [a for a in anomalies if a.window_start == spike_ws]
    assert len(spike_anoms) == 1  # deduplicated per (component, window_start)
    assert len(spike_anoms[0].evidence) >= 1

    # Save and reload via io.py
    out_json = save_models(config.output_path(dataset, "sample", "anomalies.json"), anomalies)
    reloaded = load_models(out_json, Anomaly)
    assert len(reloaded) == len(anomalies)
    assert reloaded[0].anomaly_id == anomalies[0].anomaly_id

    # LangGraph node: narrow window misses spike, retry widens window to catch it
    narrow_start = datetime(2005, 6, 2, 10, 30, tzinfo=timezone.utc) if dataset == "bgl" else datetime(2017, 5, 16, 10, 5, tzinfo=timezone.utc)
    narrow_end = datetime(2005, 6, 2, 11, 0, tzinfo=timezone.utc) if dataset == "bgl" else datetime(2017, 5, 16, 10, 15, tzinfo=timezone.utc)

    res_initial = run_sentinel(
        {
            "dataset": dataset,
            "source": "sample",
            "window_start": narrow_start,
            "window_end": narrow_end,
            "retry_count": 0,
            "lookback_minutes": 60 if dataset == "bgl" else 10,
        }
    )
    assert "anomalies" in res_initial
    assert not any(a.window_start == spike_ws for a in res_initial["anomalies"])

    res_retry = run_sentinel(
        {
            "dataset": dataset,
            "source": "sample",
            "window_start": narrow_start,
            "window_end": narrow_end,
            "retry_count": 1,
            "lookback_minutes": 60 if dataset == "bgl" else 10,
        }
    )
    assert any(a.window_start == spike_ws for a in res_retry["anomalies"])


def test_run_sentinel_handles_exceptions_gracefully(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "missing_data")
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "missing_outputs")
    store.clear_cache()

    res = run_sentinel({"dataset": "bgl", "source": "sample"})
    assert res["anomalies"] == []
    assert len(res["errors"]) == 1
    assert "sentinel:" in res["errors"][0]
