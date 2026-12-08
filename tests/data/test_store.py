"""Tests for logpulse.data.store and logpulse.data.build."""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

from logpulse import config
from logpulse.config import RAW_DIR
from logpulse.contracts import EVENT_COLUMNS, INCIDENT_COLUMNS, METRIC_COLUMNS, TEMPLATE_COLUMNS, EvidenceRef
from logpulse.data import store


def test_loaders_return_contract_schemas(processed):
    assert list(store.load_events("bgl", "sample").columns) == EVENT_COLUMNS
    assert list(store.load_metrics("bgl", "sample").columns) == METRIC_COLUMNS
    assert list(store.load_templates("bgl", "sample").columns) == TEMPLATE_COLUMNS
    inc = store.load_incidents("bgl", "sample")
    assert list(inc.columns) == INCIDENT_COLUMNS and inc["alert_types"].iloc[0] == ["KERNDTLB"]
    assert store.load_split("bgl", "sample")["dataset"] == "bgl"


def test_time_and_component_filters(processed):
    ev = store.load_events("bgl", "sample", start=datetime(2005, 6, 1, 0, 6), end="2005-06-01 00:20")
    assert ev["event_id"].tolist() == ["bgl:2", "bgl:3"]                    # start inclusive, end exclusive
    assert store.load_events("bgl", "sample", components=["R00"])["event_id"].tolist() == ["bgl:1", "bgl:3"]
    m = store.load_metrics("bgl", "sample", start=pd.Timestamp("2005-06-01 00:10", tz="UTC"), components=["R02"])
    assert set(m["component"].astype(str)) == {"R02"} and m["window_start"].min() >= pd.Timestamp("2005-06-01 00:10", tz="UTC")


def test_returned_frames_do_not_leak_column_changes(processed):
    ev = store.load_events("bgl", "sample")
    ev["extra"] = 1
    assert "extra" not in store.load_events("bgl", "sample").columns


def test_get_events_by_ids_keeps_order_and_skips_unknown(processed):
    got = store.get_events_by_ids(["bgl:3", "nope:1", "bgl:1", "bgl:999"], "sample")
    assert got["event_id"].tolist() == ["bgl:3", "bgl:1"]
    assert store.get_events_by_ids([], "sample").empty


def test_time_range_and_evidence(processed):
    start, end = store.get_time_range("bgl", "sample")
    assert start == datetime.fromisoformat("2005-06-01T00:00:00+00:00") and end.minute == 20
    ev = store.to_evidence(store.load_events("bgl", "sample"), max_items=2)
    assert len(ev) == 2 and all(isinstance(e, EvidenceRef) for e in ev)
    assert len(ev[1].snippet) == store.SNIPPET_LEN and ev[0].template_id.startswith("bgl_T")


def test_errors(processed):
    with pytest.raises(FileNotFoundError, match="logpulse.data.build"):
        store.load_events("openstack", "sample")
    with pytest.raises(ValueError):
        store.load_events("hdfs", "sample")


@pytest.mark.skipif(not (RAW_DIR / "openstack" / "openstack_abnormal.log").exists(),
                    reason="full OpenStack raw data not downloaded")
def test_build_openstack_sample_end_to_end(tmp_path, monkeypatch):
    from logpulse.data.build import build_dataset
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    store.clear_cache()
    build_dataset("openstack", "sample")
    ev = store.load_events("openstack", "sample")
    assert len(ev) == 18_434 and ev["is_alert"].sum() == 100
    assert len(store.load_incidents("openstack", "sample")) == 4
    m = store.load_metrics("openstack", "sample")
    assert m["event_count"].sum() == len(ev) and m["error_rate"].between(0, 1).all()
    store.clear_cache()


def test_filters_work_on_unsorted_files(processed, tmp_path):
    # files written by other tools may not be time-sorted: filters must not assume it
    path = tmp_path / "sample" / "bgl" / "metrics.parquet"
    m = pd.read_parquet(path).sort_values(["component", "window_start"]).reset_index(drop=True)
    m.to_parquet(path, index=False)
    store.clear_cache()
    cut = store.load_metrics("bgl", "sample", start="2005-06-01 00:05", end="2005-06-01 00:15")
    assert len(cut) == 2 * 3 and set(cut["window_start"].dt.minute) == {5, 10}
