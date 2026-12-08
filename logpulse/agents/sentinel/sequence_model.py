"""N-gram sequence model for Sentinel SEQUENCE_SURPRISE detection."""
from __future__ import annotations

import math
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

BOS_TOKEN = "<BOS>"


class NGramModel:
    """Smoothed n-gram language model over log template_id sequences."""

    def __init__(self, n: int = 3, smoothing: float = 0.01) -> None:
        if n < 1:
            raise ValueError("n must be >= 1")
        if smoothing <= 0:
            raise ValueError("smoothing must be > 0")
        self.n = n
        self.smoothing = smoothing
        self.vocab: set[str] = set()
        self.context_counts: dict[tuple[str, ...], int] = {}
        self.ngram_counts: dict[tuple[str, ...], dict[str, int]] = {}
        self.threshold: float = 1.0

    def fit(self, sequences: list[list[str]]) -> "NGramModel":
        """Fit n-gram counts and set ``self.threshold`` to 99th percentile of train surprise."""
        vocab: set[str] = set()
        context_counts: dict[tuple[str, ...], int] = defaultdict(int)
        ngram_counts: dict[tuple[str, ...], dict[str, int]] = defaultdict(lambda: defaultdict(int))

        pad = (BOS_TOKEN,) * max(0, self.n - 1)
        non_empty = [seq for seq in sequences if seq]

        for seq in non_empty:
            padded = pad + tuple(seq)
            for i, token in enumerate(seq):
                vocab.add(token)
                ctx = padded[i : i + self.n - 1] if self.n > 1 else ()
                context_counts[ctx] += 1
                ngram_counts[ctx][token] += 1

        self.vocab = vocab
        self.context_counts = dict(context_counts)
        self.ngram_counts = {ctx: dict(cnts) for ctx, cnts in ngram_counts.items()}

        if non_empty:
            train_surprises = [self.surprise(seq) for seq in non_empty]
            q99 = float(np.quantile(train_surprises, 0.99))
            self.threshold = max(q99, 1e-3)
        else:
            self.threshold = 1.0

        return self

    def next_prob(self, context: tuple[str, ...], token: str) -> float:
        """Smoothed conditional probability P(token | context)."""
        ctx_len = max(0, self.n - 1)
        if ctx_len == 0:
            ctx: tuple[str, ...] = ()
        elif len(context) < ctx_len:
            ctx = (BOS_TOKEN,) * (ctx_len - len(context)) + tuple(context)
        else:
            ctx = tuple(context[-ctx_len:])

        vocab_size = max(len(self.vocab), 1)
        total = self.context_counts.get(ctx, 0)
        count = self.ngram_counts.get(ctx, {}).get(token, 0)
        return float((count + self.smoothing) / (total + self.smoothing * vocab_size))

    def surprise(self, seq: list[str]) -> float:
        """Mean negative log probability ``-log P`` across ``seq``."""
        if not seq:
            return 0.0
        pad = (BOS_TOKEN,) * max(0, self.n - 1)
        padded = pad + tuple(seq)
        total_nll = 0.0
        for i, token in enumerate(seq):
            ctx = padded[i : i + self.n - 1] if self.n > 1 else ()
            prob = self.next_prob(ctx, token)
            total_nll += -math.log(max(prob, 1e-12))
        return float(total_nll / len(seq))

    def save(self, path: Path) -> None:
        """Serialize the fitted model to ``path`` using pickle."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "NGramModel":
        """Load a pickled ``NGramModel`` from ``path``."""
        with path.open("rb") as f:
            loaded = pickle.load(f)
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected {cls.__name__} in {path}, got {type(loaded).__name__}")
        return loaded


def _resolve_group_series(events: pd.DataFrame, by: str) -> pd.Series:
    if by in events.columns:
        series = events[by]
        if by != "component" and "component" in events.columns:
            series = series.where(series.notna() & (series.astype(str) != ""), events["component"])
        return series.fillna("UNKNOWN").astype(str)
    if "component" in events.columns:
        return events["component"].fillna("UNKNOWN").astype(str)
    return pd.Series(["UNKNOWN"] * len(events), index=events.index)


def build_sequences(
    events: pd.DataFrame,
    by: str = "component",
    max_len: int = 50,
) -> dict[str, list[str]]:
    """Build ordered template_id sequences grouped by ``by`` (truncated to last ``max_len``)."""
    if events.empty or "template_id" not in events.columns:
        return {}

    df = events.loc[events["template_id"].notna()].copy()
    if df.empty:
        return {}

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp")

    df["_group_key"] = _resolve_group_series(df, by)
    sequences: dict[str, list[str]] = {}
    for key, grp in df.groupby("_group_key", sort=False):
        seq = grp["template_id"].astype(str).tolist()
        if max_len > 0 and len(seq) > max_len:
            seq = seq[-max_len:]
        sequences[str(key)] = seq
    return sequences


def build_training_sequences(
    events: pd.DataFrame,
    dataset: str,
    max_len: int = 50,
) -> list[list[str]]:
    """Split training events into non-empty chunks of at most ``max_len`` for fitting NGramModel.

    Uses ``component`` for BGL and ``instance_id`` (falling back to ``component``) for OpenStack.
    """
    if events.empty or "template_id" not in events.columns:
        return []

    df = events.loc[events["template_id"].notna()].copy()
    if df.empty:
        return []

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp")

    by = "instance_id" if dataset == "openstack" else "component"
    df["_group_key"] = _resolve_group_series(df, by)

    chunks: list[list[str]] = []
    step = max(1, max_len)
    for _, grp in df.groupby("_group_key", sort=False):
        seq = grp["template_id"].astype(str).tolist()
        for start in range(0, len(seq), step):
            chunk = seq[start : start + step]
            if chunk:
                chunks.append(chunk)
    return chunks
