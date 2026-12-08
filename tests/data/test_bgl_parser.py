"""Tests for logpulse.data.bgl_parser (Person 1, Phase 2). Lines are real BGL lines."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from logpulse.config import RAW_DIR
from logpulse.contracts import EVENT_COLUMNS
from logpulse.data.bgl_parser import (
    PARSED_COLUMNS,
    normalize_level,
    parse_bgl_file,
    parse_bgl_line,
    rack_from_location,
    split_bgl_fields,
)

NORMAL = ("- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 "
          "RAS KERNEL INFO instruction cache parity error corrected")
ALERT = ("APPREAD 1117869872 2005.06.04 R04-M1-N4-I:J18-U11 2005-06-04-00.24.32.432192 R04-M1-N4-I:J18-U11 "
         "RAS APP FATAL ciod: failed to read message prefix on control stream (CioStream socket to 172.16.96.116:33569")
EMPTY_MSG = ("- 1120866514 2005.07.08 R02-M1-N8-C:J13-U01 2005-07-08-16.48.34.004234 R02-M1-N8-C:J13-U01 "
             "RAS KERNEL FATAL")
NO_LOCATION = ("- 1119415930 2005.06.21 - 2005-06-21-21.52.10.214285 RAS KERNEL FATAL "
               "Kill job 20251 timed out. Block freed.")
NULL_LOCATION = ("- 1117867321 2005.06.03 NULL 2005-06-03-23.42.01.994539 NULL RAS MMCS INFO "
                 "ciodb has been restarted.")
SEVERE = ("- 1118245894 2005.06.08 R33-M1-N6 2005-06-08-08.51.34.505108 R33-M1-N6 NULL DISCOVERY SEVERE "
          "Can not get assembly information for node card")
FAILURE = ("MASNORM 1119992001 2005.06.28 NULL 2005-06-28-13.53.21.974236 NULL RAS BGLMASTER FAILURE "
           "mmcs_server exited normally with exit code 13")


def test_parsed_columns_are_event_columns_without_templates():
    assert PARSED_COLUMNS == [c for c in EVENT_COLUMNS if c not in ("template_id", "template")]


def test_normal_line():
    ev = parse_bgl_line(NORMAL, 1)
    assert set(ev) == set(PARSED_COLUMNS)
    assert ev["event_id"] == "bgl:1"
    assert ev["component"] == "R02"
    assert ev["location"] == "R02-M1-N0-C:J12-U11"
    assert ev["source"] == "KERNEL"
    assert ev["level"] == "INFO"
    assert ev["is_alert"] is False and ev["alert_type"] is None
    assert ev["message"] == "instruction cache parity error corrected"


def test_timestamp_is_utc_from_unix_with_microseconds():
    ev = parse_bgl_line(NORMAL, 1)
    # full_time says 15:42:50 local (Pacific); unix 1117838570 is 22:42:50 UTC
    assert ev["timestamp"] == pd.Timestamp("2005-06-03 22:42:50.675872", tz="UTC")


def test_alert_line():
    ev = parse_bgl_line(ALERT, 7)
    assert ev["is_alert"] is True
    assert ev["alert_type"] == "APPREAD"
    assert ev["level"] == "FATAL"
    assert ev["component"] == "R04"
    assert ev["source"] == "APP"


def test_empty_message():
    ev = parse_bgl_line(EMPTY_MSG, 3)
    assert ev is not None
    assert ev["message"] == ""
    assert ev["level"] == "FATAL"


def test_missing_location_shift_is_fixed():
    ev = parse_bgl_line(NO_LOCATION, 4)
    assert ev["component"] == "UNKNOWN"
    assert ev["location"] == "-"
    assert ev["source"] == "KERNEL"
    assert ev["level"] == "FATAL"
    assert ev["message"].startswith("Kill job 20251")


def test_null_location_and_level_mapping():
    assert parse_bgl_line(NULL_LOCATION, 5)["component"] == "UNKNOWN"
    assert parse_bgl_line(SEVERE, 6)["level"] == "ERROR"
    fail = parse_bgl_line(FAILURE, 8)
    assert fail["level"] == "FATAL" and fail["alert_type"] == "MASNORM"


@pytest.mark.parametrize("bad", ["", "garbage", "- notanumber 2005.06.03 R02 x y RAS KERNEL INFO msg"])
def test_unparseable_lines_return_none(bad):
    assert parse_bgl_line(bad, 1) is None
    assert split_bgl_fields(bad) is None


def test_helpers():
    assert rack_from_location("R63-M0-N0-I:J18-U01") == "R63"
    assert rack_from_location("UNKNOWN_LOCATION") == "UNKNOWN"
    assert normalize_level("warning") == "WARNING"
    assert normalize_level("Kill") == "INFO"


def test_parse_file_matches_line_parser(tmp_path: Path):
    lines = [NORMAL, ALERT, EMPTY_MSG, "garbage", NO_LOCATION, NULL_LOCATION, SEVERE, FAILURE]
    path = tmp_path / "mini.log"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    df = parse_bgl_file(path)
    assert list(df.columns) == PARSED_COLUMNS
    assert len(df) == 7 and df.attrs["skipped_lines"] == 1
    assert str(df["timestamp"].dtype) == "datetime64[ns, UTC]"
    assert df["timestamp"].is_monotonic_increasing
    assert df["event_id"].is_unique
    by_id = df.set_index("event_id")
    for line_no, line in enumerate(lines, start=1):
        expected = parse_bgl_line(line, line_no)
        if expected is None:
            continue
        row = by_id.loc[f"bgl:{line_no}"]
        for col in ("timestamp", "component", "location", "source", "level", "raw_level", "message", "is_alert"):
            assert row[col] == expected[col], (line_no, col)


SAMPLE = RAW_DIR / "bgl" / "BGL_2k.log"


@pytest.mark.skipif(not SAMPLE.exists(), reason="run scripts/p1_download_data.py --samples first")
def test_loghub_sample_parses_completely():
    df = parse_bgl_file(SAMPLE)
    assert len(df) == 2000 and df.attrs["skipped_lines"] == 0
    assert df["is_alert"].sum() == 143
    assert set(df["level"].unique()) <= {"INFO", "WARNING", "ERROR", "FATAL"}
    assert df["component"].str.match(r"^(R\d{2}|UNKNOWN)$").all()


def test_time_slice_keeps_original_line_numbers(tmp_path: Path):
    lines = [NORMAL, ALERT, EMPTY_MSG, NO_LOCATION]           # 2005-06-03 22:42, 06-04 07:24, 07-08, 06-21
    path = tmp_path / "mini.log"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    df = parse_bgl_file(path, start="2005-06-04T00:00:00Z", end="2005-07-01T00:00:00Z")
    assert sorted(df["event_id"]) == ["bgl:2", "bgl:4"]
    assert df.attrs["skipped_lines"] == 0
