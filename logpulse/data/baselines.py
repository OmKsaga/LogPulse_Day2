"""Existing-method baselines for the scorecard ("existing methods" row). Person 1, Phase 7.

Re-implements the two detectors named in the AIT study (ait-aecid/anomaly-detection-log-datasets;
Landauer et al. 2024) on **our** processed data and **our** time split, so the numbers compare like for like:

* **New-event detection.** Learn the set of templates seen in normal training data; flag anything with an
  unseen template. Per event for BGL (as AIT's ``evaluate_events.py``), per sequence for both datasets.
* **Count-vector clustering.** Represent each sequence by its template counts; anomaly score = cosine
  distance to the nearest normal training vector (optionally idf-weighted). F1 is reported at the best
  threshold, i.e. an **upper bound** (AIT also reports maxima).

Sequences: BGL has no sequence id → 1-hour windows per rack (AIT ``--time_window 3600``);
OpenStack → one sequence per VM ``instance_id``. A sequence is anomalous if it contains an alert line.

Training uses only normal data. BGL: before ``train_end`` (chronological). OpenStack: all 4 failures are in
the train period of the time split, so (as AIT) the first ``TRAIN_FRACTION`` of *normal* instances
(chronological) are training and the rest plus all failed instances are test.

On top of detection we measure what matters for LogPulse: **lead time**. For each BGL test incident, did the
new-event detector flag a non-alert line on the same rack within ``LOOKBACK_MINUTES`` *before* it started?

    python -m logpulse.data.baselines --source full     # -> outputs/baselines.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import normalize

from logpulse.config import LOOKBACK_MINUTES, OUTPUT_DIR, TRAIN_FRACTION
from logpulse.data import store
from logpulse.io import save_json

SEQ_WINDOW_BGL = "1h"
RANDOM_TRAIN_RATIO = 0.01          # AIT's default share of normal data used for training
SEED = 42


def binary_scores(y_true, y_pred) -> dict:
    """TP/FP/TN/FN with precision, recall, F1 (positive class = anomalous)."""
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)
    tp = int((y_true & y_pred).sum()); fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum()); tn = int((~y_true & ~y_pred).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(f1, 4), "fpr": round(fp / (fp + tn), 4) if fp + tn else 0.0}


def best_threshold_scores(y_true, scores) -> dict:
    """Best-F1 threshold over all score cut-offs (upper bound) plus the scores there."""
    y_true = np.asarray(y_true, dtype=bool)
    if y_true.all() or not y_true.any():
        return {"f1": None, "note": "test set has only one class"}
    p, r, thr = precision_recall_curve(y_true, scores)
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0)[:-1]
    i = int(np.argmax(f1))
    out = binary_scores(y_true, np.asarray(scores) >= thr[i])
    out["threshold"] = round(float(thr[i]), 4)
    return out


# --------------------------------------------------------------------------- new-event detection

def new_events_per_event(events: pd.DataFrame, train_mask: np.ndarray, test_mask: np.ndarray) -> dict:
    """Train: normal events in ``train_mask``. Test: all events in ``test_mask``. Flag unseen templates."""
    tid = events["template_id"].astype(str).to_numpy()
    alert = events["is_alert"].to_numpy(dtype=bool)
    known = set(tid[train_mask & ~alert])
    pred = ~pd.Series(tid[test_mask]).isin(known).to_numpy()
    out = binary_scores(alert[test_mask], pred)
    out.update(train_events=int((train_mask & ~alert).sum()), test_events=int(test_mask.sum()),
               known_templates=len(known))
    return out


def new_event_lead_time(events: pd.DataFrame, incidents: pd.DataFrame, train_end: pd.Timestamp,
                        lookback_min: int) -> dict:
    """Share of test incidents with a new-event flag on a non-alert line of the same rack before start."""
    ts = events["timestamp"]
    alert = events["is_alert"].to_numpy(dtype=bool)
    known = set(events.loc[(ts < train_end).to_numpy() & ~alert, "template_id"].astype(str))
    flagged = events[(ts >= train_end).to_numpy() & ~alert & ~events["template_id"].astype(str).isin(known).to_numpy()]
    test_inc = incidents[incidents["start_ts"] >= train_end]
    look = pd.Timedelta(minutes=lookback_min)
    # compare as int64 nanoseconds (flagged events are time-sorted)
    by_comp = {c: g["timestamp"].astype("int64").to_numpy()
               for c, g in flagged.groupby(flagged["component"].astype(str))}
    leads = []
    for inc in test_inc.itertuples(index=False):
        t = by_comp.get(str(inc.component))
        if t is None:
            continue
        start = inc.start_ts.value
        lo, hi = np.searchsorted(t, start - look.value), np.searchsorted(t, start)
        if hi > lo:
            leads.append((start - t[lo]) / 6e10)
    n = len(test_inc)
    return {
        "lookback_min": lookback_min,
        "test_incidents": n,
        "warned_incidents": len(leads),
        "warned_share": round(len(leads) / n, 4) if n else 0.0,
        "median_lead_min": round(float(np.median(leads)), 2) if leads else None,
        "flagged_non_alert_lines": int(len(flagged)),
    }


# --------------------------------------------------------------------------- sequences + count vectors

def make_sequences(events: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """One row per event with its sequence key, first timestamp of that sequence, and label."""
    if dataset == "bgl":
        key = events["component"].astype(str) + "|" + events["timestamp"].dt.floor(SEQ_WINDOW_BGL).astype(str)
        df = pd.DataFrame({"seq": key.to_numpy(), "template_id": events["template_id"].astype(str).to_numpy(),
                           "timestamp": events["timestamp"].to_numpy(), "is_alert": events["is_alert"].to_numpy()})
    else:
        e = events[events["instance_id"].notna()]
        df = pd.DataFrame({"seq": e["instance_id"].astype(str).to_numpy(),
                           "template_id": e["template_id"].astype(str).to_numpy(),
                           "timestamp": e["timestamp"].to_numpy(), "is_alert": e["is_alert"].to_numpy()})
    return df


def sequence_table(seq_events: pd.DataFrame) -> pd.DataFrame:
    g = seq_events.groupby("seq", sort=False)
    return pd.DataFrame({"start": g["timestamp"].min(), "anomalous": g["is_alert"].any()}).sort_values("start")


def count_matrix(seq_events: pd.DataFrame, seqs: pd.Index, vocab: pd.Index) -> sparse.csr_matrix:
    e = seq_events[seq_events["seq"].isin(seqs)]
    rows = seqs.get_indexer(e["seq"])
    cols = vocab.get_indexer(e["template_id"])
    return sparse.csr_matrix((np.ones(len(e)), (rows, cols)), shape=(len(seqs), len(vocab)))


def nearest_cosine_distance(test: sparse.csr_matrix, train: sparse.csr_matrix, chunk: int = 4000) -> np.ndarray:
    """1 - max cosine similarity of each test row to any (unique) training row."""
    train = normalize(train)
    train = sparse.csr_matrix(np.unique(train.toarray(), axis=0)) if train.shape[0] else train
    test = normalize(test)
    out = np.empty(test.shape[0])
    for i in range(0, test.shape[0], chunk):
        sims = (test[i:i + chunk] @ train.T).toarray()
        out[i:i + chunk] = 1 - (sims.max(axis=1) if sims.shape[1] else 0)
    return np.clip(out, 0, 1)


def sequence_baselines(seq_events: pd.DataFrame, train_seqs: pd.Index, test_seqs: pd.Index,
                       labels: pd.Series) -> dict:
    vocab = pd.Index(sorted(seq_events["template_id"].unique()))
    X_tr = count_matrix(seq_events, train_seqs, vocab)
    X_te = count_matrix(seq_events, test_seqs, vocab)
    y = labels.loc[test_seqs].to_numpy(dtype=bool)

    seen = np.asarray(X_tr.sum(axis=0)).ravel() > 0
    new_ev = np.asarray(X_te[:, ~seen].sum(axis=1)).ravel() > 0

    df = np.asarray((X_tr > 0).sum(axis=0)).ravel()
    idf = np.log((1 + X_tr.shape[0]) / (1 + df)) + 1          # smooth idf; unseen templates get the max weight
    W = sparse.diags(idf)
    return {
        "sequences": {"train_normal": len(train_seqs), "test_normal": int((~y).sum()), "test_anomalous": int(y.sum())},
        "new_events_per_sequence": binary_scores(y, new_ev),
        "count_vector_clustering": best_threshold_scores(y, nearest_cosine_distance(X_te, X_tr)),
        "count_vector_clustering_idf": best_threshold_scores(y, nearest_cosine_distance(X_te @ W, X_tr @ W)),
    }


# --------------------------------------------------------------------------- per dataset

def bgl_baselines(source: str) -> dict:
    ev = store.load_events("bgl", source)
    inc = store.load_incidents("bgl", source)
    train_end = pd.Timestamp(store.load_split("bgl", source)["train_end"])
    is_train = (ev["timestamp"] < train_end).to_numpy()

    rng = np.random.default_rng(SEED)
    normal = ~ev["is_alert"].to_numpy(dtype=bool)
    rand_train = normal & (rng.random(len(ev)) < RANDOM_TRAIN_RATIO)

    seq_events = make_sequences(ev, "bgl")
    seqs = sequence_table(seq_events)
    in_train = seqs["start"] < train_end
    train_seqs = seqs.index[in_train & ~seqs["anomalous"]]
    test_seqs = seqs.index[~in_train]

    return {
        "new_events_per_event": {
            "chronological": new_events_per_event(ev, is_train, ~is_train),
            "random_1pct_ait_protocol": new_events_per_event(ev, rand_train, ~rand_train),
        },
        "new_event_lead_time": new_event_lead_time(ev, inc, train_end, LOOKBACK_MINUTES["bgl"]),
        **sequence_baselines(seq_events, train_seqs, test_seqs, seqs["anomalous"]),
    }


def openstack_baselines(source: str) -> dict:
    ev = store.load_events("openstack", source)
    seq_events = make_sequences(ev, "openstack")
    seqs = sequence_table(seq_events)
    normal = seqs.index[~seqs["anomalous"]]
    n_train = int(len(normal) * TRAIN_FRACTION)
    train_seqs, test_normal = normal[:n_train], normal[n_train:]
    test_seqs = test_normal.append(seqs.index[seqs["anomalous"]])
    out = sequence_baselines(seq_events, train_seqs, test_seqs, seqs["anomalous"])
    out["note"] = "only 4 anomalous instances: F1 here is very noisy"
    return out


def run_baselines(source: str = "full") -> dict:
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source,
        "protocol": __doc__.split("Usage")[0].strip().splitlines()[2:],
        "bgl": bgl_baselines(source),
        "openstack": openstack_baselines(source),
    }
    path = OUTPUT_DIR / "baselines.json" if source == "full" else OUTPUT_DIR / source / "baselines.json"
    save_json(path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute AIT-style baselines on processed data.")
    parser.add_argument("--source", choices=["sample", "full"], default="full")
    args = parser.parse_args()
    r = run_baselines(args.source)
    for ds in ("bgl", "openstack"):
        d = r[ds]
        print(f"== {ds} ({args.source})  sequences {d['sequences']}")
        if ds == "bgl":
            for k, v in d["new_events_per_event"].items():
                print(f"  new events per event [{k}]: F1 {v['f1']}  P {v['precision']}  R {v['recall']}")
            lt = d["new_event_lead_time"]
            print(f"  lead time: {lt['warned_incidents']}/{lt['test_incidents']} test incidents warned "
                  f"({lt['warned_share']:.1%}) within {lt['lookback_min']} min, median lead {lt['median_lead_min']} min")
        for k in ("new_events_per_sequence", "count_vector_clustering", "count_vector_clustering_idf"):
            v = d[k]
            print(f"  {k}: F1 {v.get('f1')}  P {v.get('precision')}  R {v.get('recall')}  thr {v.get('threshold', '-')}")


if __name__ == "__main__":
    main()
