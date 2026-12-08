"""OpenStack (nova) log parser. Person 1, Phase 3.

Line format::

    <file_name> <date> <time> <pid> <LEVEL> <logger> [<request context>] <message>
    nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 00:00:04.500 2931 INFO nova.compute.manager
        [req-3ea4052c-... - - - - -] [instance: b9000564-...] VM Started (Lifecycle Event)

* The file-name prefix is the **service** (``nova-api``, ``nova-compute``, ``nova-scheduler``),
  which becomes ``component``.
* The context block is ``[req-<uuid> <user> <tenant> - - -]`` or ``[-]``. Python traceback
  continuation lines have no context block, and a few ``oslo_service.periodic_task`` ERROR lines
  have an empty message. All of these are kept.
* API access lines carry ``status: 200 len: 1893 time: 0.2477829`` → ``status_code``, ``latency_s``.
  Compute lines carry ``Took 19.05 seconds to spawn …`` → ``duration_s``.
* Timestamps have no timezone; they are treated as UTC. Only relative time matters for this dataset.
* Ground truth: ``anomaly_labels.txt`` lists 4 VM instance ids with injected failures
  (all in ``openstack_abnormal.log``). Lines of those instances get ``is_alert=True``.

Usage::

    python -m logpulse.data.openstack_parser data/raw/openstack
"""
from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from logpulse.contracts import EVENT_COLUMNS
from logpulse.data.levels import normalize_level

logger = logging.getLogger(__name__)

DATASET = "openstack"
ALERT_TYPE = "injected_failure"
PARSED_COLUMNS = [c for c in EVENT_COLUMNS if c not in ("template_id", "template")]

LINE_RE = re.compile(
    r"^(?P<file>\S+) (?P<date>\d{4}-\d{2}-\d{2}) (?P<time>\d{2}:\d{2}:\d{2}(?:\.\d+)?) "
    r"(?P<pid>\d+) (?P<level>[A-Z]+) (?P<logger>\S+)(?: (?P<rest>.*))?$"
)
CONTEXT_RE = re.compile(r"^\[(?P<context>[^\]]*)\] ?(?P<message>.*)$")
REQ_RE = re.compile(r"\b(req-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\b")
INSTANCE_RE = re.compile(r"\[instance: ([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\]")
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
LATENCY_RE = re.compile(r"\btime: ([0-9]+(?:\.[0-9]+)?)")
STATUS_RE = re.compile(r"\bstatus: (\d{3})\b")
DURATION_RE = re.compile(r"\bTook ([0-9]+(?:\.[0-9]+)?) seconds\b")

_CATEGORICAL = ("dataset", "component", "location", "source", "level", "raw_level", "alert_type")


def service_from_filename(name: str) -> str:
    """``"nova-compute.log.1.2017-05-16_13:55:31"`` -> ``"nova-compute"``."""
    return name.split(".log", 1)[0]


def file_tag_from_path(path: Path) -> str:
    """``openstack_abnormal.log`` -> ``abnormal``; ``OpenStack_2k.log`` -> ``2k``."""
    stem = Path(path).stem
    return stem.split("_", 1)[1] if "_" in stem else stem


def _float(match: re.Match | None) -> float:
    return float(match.group(1)) if match else np.nan


def parse_openstack_line(line: str, line_no: int, file_tag: str) -> dict | None:
    """Parse one OpenStack line into an event dict (all ``EVENT_COLUMNS`` except template fields)."""
    m = LINE_RE.match(line.rstrip("\r\n"))
    if m is None:
        return None
    rest = m.group("rest") or ""
    ctx = CONTEXT_RE.match(rest)
    context, message = (ctx.group("context"), ctx.group("message")) if ctx else ("", rest)
    req = REQ_RE.search(context)
    inst = INSTANCE_RE.search(message)
    service = service_from_filename(m.group("file"))
    raw_level = m.group("level")
    return {
        "event_id": f"{DATASET}:{file_tag}:{line_no}",
        "dataset": DATASET,
        "line_no": line_no,
        "timestamp": pd.Timestamp(f"{m.group('date')} {m.group('time')}", tz="UTC"),
        "component": service,
        "location": service,
        "source": m.group("logger"),
        "level": normalize_level(raw_level),
        "raw_level": raw_level,
        "message": message,
        "request_id": req.group(1) if req else None,
        "instance_id": inst.group(1) if inst else None,
        "latency_s": _float(LATENCY_RE.search(message)),
        "status_code": _float(STATUS_RE.search(message)),
        "duration_s": _float(DURATION_RE.search(message)),
        "is_alert": False,
        "alert_type": None,
    }


def parse_openstack_file(path: Path, file_tag: str | None = None) -> pd.DataFrame:
    """Parse one OpenStack log file. Skipped-line count is in ``df.attrs["skipped_lines"]``."""
    tag = file_tag or file_tag_from_path(path)
    rows, skipped = [], 0
    with Path(path).open(encoding="utf-8", errors="replace", newline="") as fh:
        for line_no, line in enumerate(fh, start=1):
            ev = parse_openstack_line(line, line_no, tag)
            if ev is None:
                skipped += 1
            else:
                rows.append(ev)
    df = pd.DataFrame(rows, columns=PARSED_COLUMNS)
    df.attrs["skipped_lines"] = skipped
    if skipped:
        logger.warning("OpenStack: skipped %d unparseable lines in %s", skipped, path)
    return df


def default_openstack_paths(raw_dir: Path) -> list[Path]:
    """The three full-dataset files (normal1, normal2, abnormal), excluding the 2k sample."""
    # glob is case-insensitive on Windows, so exclude the OpenStack_2k.log sample explicitly
    return sorted(p for p in Path(raw_dir).glob("openstack_*.log") if file_tag_from_path(p) != "2k")


def parse_openstack_files(paths: list[Path]) -> pd.DataFrame:
    """Parse several OpenStack files into one events frame, sorted by timestamp (no labels applied)."""
    frames, skipped = [], 0
    for path in paths:
        df = parse_openstack_file(path)
        skipped += df.attrs["skipped_lines"]
        frames.append(df)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=PARSED_COLUMNS)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.as_unit("ns")
    out["line_no"] = out["line_no"].astype("int64")
    for col in ("latency_s", "status_code", "duration_s"):
        out[col] = out[col].astype("float64")
    out["is_alert"] = out["is_alert"].astype(bool)
    out = out.sort_values(["timestamp", "event_id"], kind="stable").reset_index(drop=True)
    out.attrs["skipped_lines"] = skipped
    return out


def load_openstack_labels(path: Path) -> set[str]:
    """Instance uuids listed in ``anomaly_labels.txt`` (header and blank lines are ignored)."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return {m.group(0) for line in text.splitlines() if (m := UUID_RE.fullmatch(line.strip()))}


def apply_openstack_labels(df: pd.DataFrame, labels: set[str]) -> pd.DataFrame:
    """Mark lines of labelled instances: ``is_alert=True``, ``alert_type="injected_failure"``.

    Also stores ``category`` dtypes for low-cardinality columns. Returns a new frame.
    """
    out = df.copy()
    is_alert = out["instance_id"].isin(labels).to_numpy()
    out["is_alert"] = is_alert
    out["alert_type"] = pd.Series(np.where(is_alert, ALERT_TYPE, None), index=out.index, dtype="object")
    for col in _CATEGORICAL:
        out[col] = out[col].astype("category")
    out.attrs = dict(df.attrs)
    return out


def summarize(df: pd.DataFrame) -> dict:
    return {
        "events": len(df),
        "skipped_lines": df.attrs.get("skipped_lines", 0),
        "start": str(df["timestamp"].min()),
        "end": str(df["timestamp"].max()),
        "services": df["component"].value_counts().to_dict(),
        "levels": df["level"].value_counts().to_dict(),
        "with_request_id": int(df["request_id"].notna().sum()),
        "with_instance_id": int(df["instance_id"].notna().sum()),
        "api_latency_lines": int(df["latency_s"].notna().sum()),
        "duration_lines": int(df["duration_s"].notna().sum()),
        "alert_lines": int(df["is_alert"].sum()),
        "alert_instances": int(df.loc[df["is_alert"], "instance_id"].nunique()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse OpenStack logs and print a summary.")
    parser.add_argument("path", type=Path, help="a .log file or the data/raw/openstack directory")
    args = parser.parse_args()
    if args.path.is_dir():
        df = parse_openstack_files(default_openstack_paths(args.path))
        labels_file = args.path / "anomaly_labels.txt"
        if labels_file.exists():
            df = apply_openstack_labels(df, load_openstack_labels(labels_file))
    else:
        df = parse_openstack_files([args.path])
    for k, v in summarize(df).items():
        print(f"{k:18s} {v}")


if __name__ == "__main__":
    main()
