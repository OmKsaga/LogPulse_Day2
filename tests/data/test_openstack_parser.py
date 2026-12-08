"""Tests for logpulse.data.openstack_parser (Person 1, Phase 3). Lines are real OpenStack lines."""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from logpulse.config import RAW_DIR
from logpulse.data.openstack_parser import (
    ALERT_TYPE,
    PARSED_COLUMNS,
    apply_openstack_labels,
    default_openstack_paths,
    file_tag_from_path,
    load_openstack_labels,
    parse_openstack_files,
    parse_openstack_line,
    service_from_filename,
)

LIFECYCLE = ("nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 00:00:04.500 2931 INFO nova.compute.manager "
             "[req-3ea4052c-895d-4b64-9e2d-04d64c4d94ab - - - - -] "
             "[instance: b9000564-fe1a-409b-b8cc-1e88b294cd1d] VM Started (Lifecycle Event)")
API = ("nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi_compute.wsgi.server "
       "[req-38101a0b-2096-447d-96ea-a692162415ae 113d3a99c3da401fbd62cc2caa5b96d2 "
       "54fadb412c4e40cdbaed9335e4c35a9e - - -] 10.11.10.1 "
       "\"GET /v2/54fadb412c4e40cdbaed9335e4c35a9e/servers/detail HTTP/1.1\" status: 200 len: 1893 time: 0.2477829")
SPAWN = ("nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 00:00:05.303 2931 INFO nova.compute.manager "
         "[req-8e64797b-fb99-4c8a-87e5-9a8de673412f 113d3a99c3da401fbd62cc2caa5b96d2 "
         "54fadb412c4e40cdbaed9335e4c35a9e - - -] [instance: b9000564-fe1a-409b-b8cc-1e88b294cd1d] "
         "Took 19.05 seconds to spawn the instance on the hypervisor.")
NO_REQ = ("nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 00:00:20.345 2931 WARNING nova.virt.libvirt.imagecache "
          "[-] Unknown base file: /var/lib/nova/instances/_base/a489c868f0c37da93b76227c91bb03908ac0e742")
TRACEBACK = ("nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 03:19:45.356 2931 ERROR oslo_service.periodic_task "
             "Traceback (most recent call last):")
EMPTY = "nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 03:19:45.356 2931 ERROR oslo_service.periodic_task"
CRITICAL = ("nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:01.000 25746 CRITICAL nova "
            "[-] something went badly wrong")


def test_lifecycle_line():
    ev = parse_openstack_line(LIFECYCLE, 12, "normal1")
    assert set(ev) == set(PARSED_COLUMNS)
    assert ev["event_id"] == "openstack:normal1:12"
    assert ev["component"] == ev["location"] == "nova-compute"
    assert ev["source"] == "nova.compute.manager"
    assert ev["request_id"] == "req-3ea4052c-895d-4b64-9e2d-04d64c4d94ab"
    assert ev["instance_id"] == "b9000564-fe1a-409b-b8cc-1e88b294cd1d"
    assert ev["message"].startswith("[instance: b9000564") and ev["message"].endswith("VM Started (Lifecycle Event)")
    assert ev["timestamp"] == pd.Timestamp("2017-05-16 00:00:04.500", tz="UTC")
    assert ev["is_alert"] is False and ev["alert_type"] is None


def test_api_line_metrics():
    ev = parse_openstack_line(API, 1, "normal1")
    assert ev["component"] == "nova-api"
    assert ev["status_code"] == 200
    assert ev["latency_s"] == pytest.approx(0.2477829)
    assert math.isnan(ev["duration_s"])
    assert ev["instance_id"] is None


def test_spawn_duration():
    ev = parse_openstack_line(SPAWN, 2, "normal1")
    assert ev["duration_s"] == pytest.approx(19.05)
    assert math.isnan(ev["latency_s"]) and math.isnan(ev["status_code"])


def test_lines_without_request_context():
    ev = parse_openstack_line(NO_REQ, 3, "normal1")
    assert ev["request_id"] is None and ev["level"] == "WARNING"
    assert ev["message"].startswith("Unknown base file:")

    tb = parse_openstack_line(TRACEBACK, 4, "normal1")
    assert tb["level"] == "ERROR" and tb["message"] == "Traceback (most recent call last):"

    empty = parse_openstack_line(EMPTY, 5, "normal1")
    assert empty is not None and empty["message"] == "" and empty["source"] == "oslo_service.periodic_task"


def test_critical_maps_to_fatal():
    assert parse_openstack_line(CRITICAL, 6, "normal1")["level"] == "FATAL"


@pytest.mark.parametrize("bad", ["", "garbage line", "nova-api.log 2017-05-16 not-a-time 1 INFO x"])
def test_unparseable_lines(bad):
    assert parse_openstack_line(bad, 1, "normal1") is None


def test_name_helpers():
    assert service_from_filename("nova-scheduler.log.1.2017-05-16_13:53:08") == "nova-scheduler"
    assert file_tag_from_path(Path("openstack_abnormal.log")) == "abnormal"
    assert file_tag_from_path(Path("OpenStack_2k.log")) == "2k"


def test_labels_and_files(tmp_path: Path):
    (tmp_path / "openstack_normal1.log").write_text("\n".join([API, LIFECYCLE, "garbage", SPAWN]) + "\n")
    (tmp_path / "openstack_abnormal.log").write_text(NO_REQ + "\n")
    (tmp_path / "OpenStack_2k.log").write_text(API + "\n")
    (tmp_path / "anomaly_labels.txt").write_text(
        "The following VM instances have injected anomalies as observed in openstack_abnormal.log.\n\n"
        "b9000564-fe1a-409b-b8cc-1e88b294cd1d\n")

    paths = default_openstack_paths(tmp_path)
    assert [p.name for p in paths] == ["openstack_abnormal.log", "openstack_normal1.log"]

    labels = load_openstack_labels(tmp_path / "anomaly_labels.txt")
    assert labels == {"b9000564-fe1a-409b-b8cc-1e88b294cd1d"}

    df = apply_openstack_labels(parse_openstack_files(paths), labels)
    assert list(df.columns) == PARSED_COLUMNS
    assert len(df) == 4 and df.attrs["skipped_lines"] == 1
    assert str(df["timestamp"].dtype) == "datetime64[ns, UTC]"
    assert df["timestamp"].is_monotonic_increasing and df["event_id"].is_unique
    assert df["is_alert"].sum() == 2                                   # the two lines of the labelled instance
    assert set(df.loc[df["is_alert"], "alert_type"]) == {ALERT_TYPE}
    assert df.loc[~df["is_alert"], "alert_type"].isna().all()


FULL_DIR = RAW_DIR / "openstack"
SAMPLE = FULL_DIR / "OpenStack_2k.log"


@pytest.mark.skipif(not SAMPLE.exists(), reason="run scripts/p1_download_data.py --samples first")
def test_loghub_sample_parses_completely():
    df = parse_openstack_files([SAMPLE])
    assert len(df) == 2000 and df.attrs["skipped_lines"] == 0
    assert set(df["component"].unique()) == {"nova-api", "nova-compute", "nova-scheduler"}
    assert df["event_id"].str.startswith("openstack:2k:").all()


@pytest.mark.skipif(not (FULL_DIR / "anomaly_labels.txt").exists(), reason="full OpenStack dataset not downloaded")
def test_full_dataset_labels():
    labels = load_openstack_labels(FULL_DIR / "anomaly_labels.txt")
    assert len(labels) == 4
