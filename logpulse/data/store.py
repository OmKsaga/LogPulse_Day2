"""Read API for processed data: the only way agents read data (architecture §8.1). Person 1.

Files are loaded once and cached in memory. Returned frames are shallow copies: adding or replacing a
column is safe, but do not modify values in place.

Time filters: ``start`` is inclusive, ``end`` is exclusive, both UTC (naive datetimes are treated as UTC).

Build the files first::

    python -m logpulse.data.build --dataset bgl --source sample
"""
from __future__ import annotations

from datetime import datetime
from functools import lru_cache

import numpy as np
import pandas as pd

from logpulse import config
from logpulse.config import DATASETS, DEFAULT_SOURCE, SOURCES
from logpulse.contracts import EvidenceRef
from logpulse.io import load_json

SNIPPET_LEN = 240


def _check(dataset: str, source: str) -> None:
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {DATASETS}")
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; expected one of {SOURCES}")


def _path(dataset: str, source: str, name: str):
    _check(dataset, source)
    path = config.processed_path(dataset, source, name)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it: python -m logpulse.data.build --dataset {dataset} --source {source}")
    return path


@lru_cache(maxsize=None)
def _read_parquet(dataset: str, source: str, name: str) -> pd.DataFrame:
    return pd.read_parquet(_path(dataset, source, name))


@lru_cache(maxsize=None)
def _event_index(dataset: str, source: str) -> pd.Index:
    return pd.Index(_read_parquet(dataset, source, "events.parquet")["event_id"].astype(str))


def clear_cache() -> None:
    """Forget loaded files (after a rebuild, or in tests)."""
    _read_parquet.cache_clear()
    _read_incidents.cache_clear()
    _event_index.cache_clear()


def _utc(t: datetime | str | None) -> pd.Timestamp | None:
    if t is None:
        return None
    ts = pd.Timestamp(t)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _filter(df: pd.DataFrame, time_col: str, start, end, components: list[str] | None) -> pd.DataFrame:
    """Time cut is a binary search when rows are sorted by ``time_col`` (every build is), else a mask."""
    times = df[time_col]
    if times.is_monotonic_increasing:
        lo = 0 if start is None else int(times.searchsorted(_utc(start), side="left"))
        hi = len(df) if end is None else int(times.searchsorted(_utc(end), side="left"))
        out = df.iloc[lo:hi]
    else:
        mask = pd.Series(True, index=df.index)
        if start is not None:
            mask &= times >= _utc(start)
        if end is not None:
            mask &= times < _utc(end)
        out = df[mask]
    if components is not None:
        out = out[out["component"].astype(str).isin([str(c) for c in components])]
    return out.copy(deep=False)


def load_events(dataset: str, source: str = DEFAULT_SOURCE, start: datetime | None = None,
                end: datetime | None = None, components: list[str] | None = None) -> pd.DataFrame:
    """Events (``EVENT_COLUMNS``), sorted by timestamp."""
    return _filter(_read_parquet(dataset, source, "events.parquet"), "timestamp", start, end, components)


def load_metrics(dataset: str, source: str = DEFAULT_SOURCE, start: datetime | None = None,
                 end: datetime | None = None, components: list[str] | None = None) -> pd.DataFrame:
    """Window metrics (``METRIC_COLUMNS``), sorted by (window_start, component); filters on ``window_start``."""
    return _filter(_read_parquet(dataset, source, "metrics.parquet"), "window_start", start, end, components)


def load_templates(dataset: str, source: str = DEFAULT_SOURCE) -> pd.DataFrame:
    """Templates table (``TEMPLATE_COLUMNS``)."""
    return _read_parquet(dataset, source, "templates.parquet").copy(deep=False)


def load_incidents(dataset: str, source: str = DEFAULT_SOURCE) -> pd.DataFrame:
    """Ground-truth incidents (``INCIDENT_COLUMNS``). Evaluation and pattern mining only."""
    return _read_incidents(dataset, source).copy(deep=False)


@lru_cache(maxsize=None)
def _read_incidents(dataset: str, source: str) -> pd.DataFrame:
    df = _read_parquet(dataset, source, "incidents.parquet").copy()
    df["alert_types"] = df["alert_types"].map(lambda v: [str(x) for x in v])   # Parquet gives arrays
    return df


def load_split(dataset: str, source: str = DEFAULT_SOURCE) -> dict:
    """``{dataset, source, start, train_end, end}`` with ISO UTC strings."""
    return dict(load_json(_path(dataset, source, "split.json")))


def get_events_by_ids(event_ids: list[str], source: str = DEFAULT_SOURCE) -> pd.DataFrame:
    """Events for the given ids (any mix of datasets), in the order given. Unknown ids are skipped."""
    frames = []
    ids = pd.Series(list(event_ids), dtype="object").astype(str)
    order = pd.Series(np.arange(len(ids)), index=ids.to_numpy())
    for dataset in DATASETS:
        wanted = ids[ids.str.startswith(f"{dataset}:")]
        if wanted.empty:
            continue
        pos = _event_index(dataset, source).get_indexer(wanted.to_numpy())
        found = _read_parquet(dataset, source, "events.parquet").iloc[pos[pos >= 0]]
        frames.append(found)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames) if len(frames) > 1 else frames[0]
    rank = out["event_id"].astype(str).map(order.groupby(level=0).first())
    return out.iloc[np.argsort(rank.to_numpy(), kind="stable")].reset_index(drop=True)


def get_time_range(dataset: str, source: str = DEFAULT_SOURCE) -> tuple[datetime, datetime]:
    """(first, last) event timestamp as UTC datetimes."""
    ts = _read_parquet(dataset, source, "events.parquet")["timestamp"]
    return ts.iloc[0].to_pydatetime(), ts.iloc[-1].to_pydatetime()


def to_evidence(rows: pd.DataFrame, max_items: int = 5) -> list[EvidenceRef]:
    """First ``max_items`` rows as ``EvidenceRef``; snippet = message truncated to 240 chars.

    Redaction (``redact_text``) is applied later by the Advisor (Person 4).
    """
    out = []
    for r in rows.head(max_items).itertuples(index=False):
        out.append(EvidenceRef(
            event_id=str(r.event_id),
            timestamp=pd.Timestamp(r.timestamp).to_pydatetime(),
            component=str(r.component),
            template_id=str(r.template_id),
            level=str(r.level),
            snippet=str(r.message or "")[:SNIPPET_LEN],
        ))
    return out
