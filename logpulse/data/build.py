"""End-to-end data build: raw logs → Parquet tables + ``split.json``. Person 1.

parse → labels (OpenStack) → templates → metrics → ground-truth incidents → split, written to
``data/processed/{source}/{dataset}/``::

    python -m logpulse.data.build --dataset bgl --source sample
    python -m logpulse.data.build --dataset all --source full

``sample`` is a **contiguous slice of the full data** (the Loghub 2k files are too sparse for window
metrics: BGL_2k spreads 2,000 lines over 213 days, OpenStack_2k has none of the failed VMs):

* BGL: one week, 2005-11-21 → 2005-11-28 of ``BGL.log`` (~69k lines, ~930 incidents, train and test both
  have incidents). ``event_id`` / ``line_no`` are the same as in the full build.
* OpenStack: ``openstack_abnormal.log`` (18k lines, ~2 h, all 4 labelled failed VMs).

Both need the full raw files: ``python scripts/p1_download_data.py``.
"""
from __future__ import annotations

import argparse
import logging
import time

import pandas as pd

from logpulse.config import DATASETS, RAW_DIR, SOURCES, processed_path
from logpulse.data.bgl_parser import parse_bgl_file
from logpulse.data.incidents import build_ground_truth_incidents
from logpulse.data.metrics import build_window_metrics
from logpulse.data.openstack_parser import (
    apply_openstack_labels,
    default_openstack_paths,
    load_openstack_labels,
    parse_openstack_files,
)
from logpulse.data.split import compute_split, count_by_period
from logpulse.data.templates import assign_templates

logger = logging.getLogger(__name__)

BGL_SAMPLE_WINDOW = ("2005-11-21T00:00:00Z", "2005-11-28T00:00:00Z")
OPENSTACK_SAMPLE_FILES = ("openstack_abnormal.log",)
OUTPUT_FILES = ("events.parquet", "templates.parquet", "metrics.parquet", "incidents.parquet", "split.json")


def _require(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Download the raw data: python scripts/p1_download_data.py")
    return path


def load_raw_events(dataset: str, source: str) -> pd.DataFrame:
    """Parsed (and for OpenStack, labelled) events without template columns."""
    if dataset == "bgl":
        path = _require(RAW_DIR / "bgl" / "BGL.log")
        start, end = BGL_SAMPLE_WINDOW if source == "sample" else (None, None)
        return parse_bgl_file(path, start=start, end=end)

    raw = RAW_DIR / "openstack"
    if source == "sample":
        paths = [_require(raw / name) for name in OPENSTACK_SAMPLE_FILES]
    else:
        paths = default_openstack_paths(raw)
        if not paths:
            _require(raw / "openstack_normal1.log")
    df = parse_openstack_files(paths)
    return apply_openstack_labels(df, load_openstack_labels(_require(raw / "anomaly_labels.txt")))


def build_dataset(dataset: str, source: str) -> None:
    """Build every processed file for one dataset and source."""
    if dataset not in DATASETS or source not in SOURCES:
        raise ValueError(f"dataset must be in {DATASETS}, source in {SOURCES}")
    t0 = time.perf_counter()
    timings = {}

    def lap(name: str) -> None:
        nonlocal t0
        timings[name] = round(time.perf_counter() - t0, 1)
        t0 = time.perf_counter()

    raw = load_raw_events(dataset, source); lap("parse")
    events, templates = assign_templates(raw, dataset); lap("templates")
    metrics = build_window_metrics(events, dataset); lap("metrics")
    incidents = build_ground_truth_incidents(events, dataset)
    split = compute_split(events, dataset, source, write=False); lap("incidents+split")

    out_dir = processed_path(dataset, source, "")
    out_dir.mkdir(parents=True, exist_ok=True)
    events.to_parquet(processed_path(dataset, source, "events.parquet"), index=False)
    templates.to_parquet(processed_path(dataset, source, "templates.parquet"), index=False)
    metrics.to_parquet(processed_path(dataset, source, "metrics.parquet"), index=False)
    incidents.to_parquet(processed_path(dataset, source, "incidents.parquet"), index=False)
    compute_split(events, dataset, source, write=True); lap("write")

    periods = count_by_period(incidents, split)
    print(f"[{dataset}/{source}] events {len(events):,} (skipped {raw.attrs.get('skipped_lines', 0)}) | "
          f"templates {len(templates):,} | metric rows {len(metrics):,} | "
          f"incidents {len(incidents):,} (train {periods['train']}, test {periods['test']}) | "
          f"alert lines {int(events['is_alert'].sum()):,}")
    print(f"[{dataset}/{source}] {split['start']} → {split['end']}, train_end {split['train_end']}")
    print(f"[{dataset}/{source}] seconds {timings} → {out_dir}")
    if dataset == "bgl" and periods["test"] < 10:
        print(f"[{dataset}/{source}] WARNING: fewer than 10 test incidents; tell the team (TRAIN_FRACTION)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build processed LogPulse data.")
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], required=True)
    parser.add_argument("--source", choices=SOURCES, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for dataset in (DATASETS if args.dataset == "all" else (args.dataset,)):
        build_dataset(dataset, args.source)


if __name__ == "__main__":
    main()
