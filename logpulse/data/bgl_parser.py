"""BGL (Blue Gene/L) log parser. Person 1, Phase 2.

A BGL line has 10 space-separated fields::

    label unix_ts date node full_time node type facility level message...

``label`` is ``-`` for normal lines, otherwise an alert category tag (ground truth).

Quirks found during Phase 1 exploration (notebooks/p1_explore.ipynb):

* 34,470 lines have an **empty message** (only 9 fields).
* 306 lines have location ``-`` **and no repeated location field**, so every later
  column shifts left by one (e.g. ``- 1119415930 2005.06.21 - 2005-06-21-... RAS KERNEL FATAL Kill job ...``).
* ``full_time`` is **local time (US Pacific)**, not UTC: unix ``1117838570`` is
  ``2005-06-03 22:42:50 UTC`` while ``full_time`` reads ``2005-06-03-15.42.50``. We therefore take
  the UTC second from ``unix_ts`` and only the microseconds from ``full_time``.

Usage::

    python -m logpulse.data.bgl_parser data/raw/bgl/BGL_2k.log
"""
from __future__ import annotations

import argparse
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from logpulse.contracts import EVENT_COLUMNS
from logpulse.data.levels import DEFAULT_LEVEL, LEVEL_MAP, normalize_level

logger = logging.getLogger(__name__)

DATASET = "bgl"

# Every event column except the ones Phase 4 (templates.assign_templates) adds.
PARSED_COLUMNS = [c for c in EVENT_COLUMNS if c not in ("template_id", "template")]

_RACK_RE = re.compile(r"^R\d{2}")
_MICROS_RE = re.compile(r"\.(\d{1,6})$")
_LOCATIONLESS_TYPES = ("RAS", "NULL")
_CATEGORICAL = ("dataset", "component", "source", "level", "raw_level", "alert_type")


def rack_from_location(location: str) -> str:
    """``"R02-M1-N0-C:J12-U11"`` -> ``"R02"``; ``NULL``, ``UNKNOWN_LOCATION``, ``-`` -> ``"UNKNOWN"``."""
    return location[:3] if _RACK_RE.match(location) else "UNKNOWN"


def split_bgl_fields(line: str) -> list[str] | None:
    """Split one raw line into exactly 10 fields, fixing the known quirks. ``None`` if unparseable."""
    raw = line.rstrip("\r\n")
    parts = raw.split(" ", 9)
    if len(parts) >= 6 and parts[3] == "-" and parts[5] in _LOCATIONLESS_TYPES:
        parts = raw.split(" ", 8)
        parts.insert(5, "-")
    if len(parts) == 9:
        parts.append("")
    if len(parts) != 10 or not parts[1].isdigit():
        return None
    return parts


def _micros(full_time: str) -> int:
    m = _MICROS_RE.search(full_time)
    return int(m.group(1).ljust(6, "0")) if m else 0


def parse_bgl_line(line: str, line_no: int) -> dict | None:
    """Parse one BGL line into an event dict (all ``EVENT_COLUMNS`` except template fields)."""
    parts = split_bgl_fields(line)
    if parts is None:
        return None
    label, unix_ts, _date, _node, full_time, location, _type, facility, raw_level, message = parts
    ts = datetime.fromtimestamp(int(unix_ts), tz=timezone.utc).replace(microsecond=_micros(full_time))
    is_alert = label != "-"
    return {
        "event_id": f"{DATASET}:{line_no}",
        "dataset": DATASET,
        "line_no": line_no,
        "timestamp": pd.Timestamp(ts),
        "component": rack_from_location(location),
        "location": location,
        "source": facility,
        "level": normalize_level(raw_level),
        "raw_level": raw_level,
        "message": message,
        "request_id": None,
        "instance_id": None,
        "latency_s": np.nan,
        "status_code": np.nan,
        "duration_s": np.nan,
        "is_alert": is_alert,
        "alert_type": label if is_alert else None,
    }


def _chunk_to_frame(rows: list[list[str]], line_nos: list[int]) -> pd.DataFrame:
    """Vectorised conversion of split fields to the event schema (much faster than per-line dicts)."""
    if not rows:
        return pd.DataFrame(columns=PARSED_COLUMNS)
    cols = list(zip(*rows))
    label, unix_ts, _date, _node, full_time, location, _type, facility, raw_level, message = cols

    seconds = pd.to_datetime(np.asarray(unix_ts, dtype="int64"), unit="s", utc=True)
    micros = pd.Series(full_time).str.extract(r"\.(\d{1,6})$")[0].fillna("0").str.ljust(6, "0").astype("int64")
    timestamp = seconds + pd.to_timedelta(micros.to_numpy(), unit="us")

    label_s = pd.Series(label, dtype="object")
    is_alert = (label_s != "-").to_numpy()
    location_s = pd.Series(location, dtype="object")
    raw_level_s = pd.Series(raw_level, dtype="object")
    n = len(rows)

    return pd.DataFrame(
        {
            "event_id": [f"{DATASET}:{i}" for i in line_nos],
            "dataset": DATASET,
            "line_no": np.asarray(line_nos, dtype="int64"),
            "timestamp": timestamp,
            "component": location_s.map(rack_from_location).to_numpy(),
            "location": location_s.to_numpy(),
            "source": list(facility),
            "level": raw_level_s.str.upper().map(LEVEL_MAP).fillna(DEFAULT_LEVEL).to_numpy(),
            "raw_level": raw_level_s.to_numpy(),
            "message": list(message),
            "request_id": pd.Series([None] * n, dtype="object"),
            "instance_id": pd.Series([None] * n, dtype="object"),
            "latency_s": np.full(n, np.nan),
            "status_code": np.full(n, np.nan),
            "duration_s": np.full(n, np.nan),
            "is_alert": is_alert,
            "alert_type": label_s.where(is_alert, None).to_numpy(),
        },
        columns=PARSED_COLUMNS,
    )


def _unix_bounds(start, end) -> tuple[int | None, int | None]:
    lo = None if start is None else int(pd.Timestamp(start).timestamp())
    hi = None if end is None else int(pd.Timestamp(end).timestamp())
    return lo, hi


def iter_bgl_chunks(path: Path, limit: int | None = None, chunk_size: int = 250_000,
                    start=None, end=None) -> Iterator[tuple[pd.DataFrame, int]]:
    """Yield ``(events_chunk, skipped_lines_in_chunk)`` while streaming the file.

    ``start`` (inclusive) / ``end`` (exclusive), UTC, keep only lines in that time range; their
    ``line_no`` (and so ``event_id``) stay the same as in the full file.
    """
    lo, hi = _unix_bounds(start, end)
    rows: list[list[str]] = []
    line_nos: list[int] = []
    skipped = 0
    with Path(path).open(encoding="utf-8", errors="replace", newline="") as fh:
        for line_no, line in enumerate(fh, start=1):
            if limit is not None and line_no > limit:
                break
            parts = split_bgl_fields(line)
            if parts is None:
                skipped += 1
                continue
            if lo is not None or hi is not None:
                ts = int(parts[1])
                if (lo is not None and ts < lo) or (hi is not None and ts >= hi):
                    continue
            rows.append(parts)
            line_nos.append(line_no)
            if len(rows) >= chunk_size:
                yield _chunk_to_frame(rows, line_nos), skipped
                rows, line_nos, skipped = [], [], 0
    if rows or skipped:
        yield _chunk_to_frame(rows, line_nos), skipped


def parse_bgl_file(path: Path, limit: int | None = None, start=None, end=None) -> pd.DataFrame:
    """Parse ``BGL.log`` / ``BGL_2k.log`` into an events DataFrame (no template columns yet).

    Low-cardinality text columns are stored as ``category`` to keep the 4.7M-row frame small.
    The number of skipped (unparseable) lines is in ``df.attrs["skipped_lines"]``.
    ``start`` / ``end`` (UTC, end exclusive) cut a time slice; used for the ``sample`` build.
    """
    frames, skipped = [], 0
    for chunk, chunk_skipped in iter_bgl_chunks(path, limit=limit, start=start, end=end):
        frames.append(chunk)
        skipped += chunk_skipped
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=PARSED_COLUMNS)
    for col in _CATEGORICAL:
        df[col] = df[col].astype("category")
    df["is_alert"] = df["is_alert"].astype(bool)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.as_unit("ns")   # contract: datetime64[ns, UTC]
    df = df.sort_values(["timestamp", "line_no"], kind="stable").reset_index(drop=True)
    df.attrs["skipped_lines"] = skipped
    if skipped:
        logger.warning("BGL: skipped %d unparseable lines in %s", skipped, path)
    return df


def summarize(df: pd.DataFrame) -> dict:
    """Small summary used by the CLI and the dataset profile."""
    return {
        "events": len(df),
        "skipped_lines": df.attrs.get("skipped_lines", 0),
        "start": str(df["timestamp"].min()),
        "end": str(df["timestamp"].max()),
        "components": int(df["component"].nunique()),
        "alert_share": round(float(df["is_alert"].mean()), 4) if len(df) else 0.0,
        "levels": df["level"].value_counts().to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse a BGL log file and print a summary.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    df = parse_bgl_file(args.path, limit=args.limit)
    for k, v in summarize(df).items():
        print(f"{k:14s} {v}")
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
