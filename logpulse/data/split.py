"""Time-based train/test split. Person 1.

``train_end = start + TRAIN_FRACTION * (end - start)``. Everything learned (baselines, known templates,
failure patterns) must use only ``timestamp < train_end``; evaluation uses ``timestamp >= train_end``.
"""
from __future__ import annotations

import pandas as pd

from logpulse.config import TRAIN_FRACTION, processed_path
from logpulse.io import save_json


def compute_split(events: pd.DataFrame, dataset: str, source: str, write: bool = True) -> dict:
    """Split dict ``{dataset, source, start, train_end, end}`` (ISO UTC); writes ``split.json`` if ``write``."""
    start, end = events["timestamp"].min(), events["timestamp"].max()
    # microsecond precision: Python datetimes (used by every agent) cannot hold nanoseconds
    train_end = (start + (end - start) * TRAIN_FRACTION).floor("us")
    split = {
        "dataset": dataset,
        "source": source,
        "start": start.isoformat(),
        "train_end": train_end.isoformat(),
        "end": end.isoformat(),
    }
    if write:
        save_json(processed_path(dataset, source, "split.json"), split)
    return split


def count_by_period(incidents: pd.DataFrame, split: dict) -> dict:
    """How many incidents start in the train vs. test period."""
    train_end = pd.Timestamp(split["train_end"])
    train = int((incidents["start_ts"] < train_end).sum())
    return {"train": train, "test": int(len(incidents) - train)}
