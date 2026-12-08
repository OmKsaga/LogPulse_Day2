"""Sentinel agent: model loading/fitting, full scan, LangGraph node, and CLI."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Iterable

import pandas as pd

from logpulse.agents.sentinel.baseline import (
    Baseline,
    fit_baseline,
    load_baseline,
    save_baseline,
)
from logpulse.agents.sentinel.detectors import (
    detect_corrected_error_trend,
    detect_latency_spikes,
    detect_new_templates,
    detect_rate_spikes,
    detect_sequence_surprise,
)
from logpulse.agents.sentinel.evidence import attach_evidence
from logpulse.agents.sentinel.sequence_model import NGramModel, build_training_sequences
from logpulse.config import DEFAULT_SOURCE, LOOKBACK_MINUTES, output_path
from logpulse.contracts import Anomaly, PipelineState, Severity
from logpulse.data import store
from logpulse.io import save_models

_SEVERITY_RANK = {
    Severity.CRITICAL: 4,
    Severity.HIGH: 3,
    Severity.MEDIUM: 2,
    Severity.LOW: 1,
}


def _to_utc_datetime(ts: datetime | pd.Timestamp | str) -> datetime:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("UTC")
    else:
        parsed = parsed.tz_convert("UTC")
    return parsed.to_pydatetime()


def load_or_fit_models(dataset: str, source: str) -> tuple[Baseline, NGramModel]:
    """Load cached Baseline and NGramModel, or fit on train period and cache them."""
    baseline_path = output_path(dataset, source, "baseline.pkl")
    ngram_path = output_path(dataset, source, "ngram.pkl")

    if baseline_path.exists() and ngram_path.exists():
        return load_baseline(baseline_path), NGramModel.load(ngram_path)

    split = store.load_split(dataset, source)
    train_end = _to_utc_datetime(split["train_end"])

    metrics_train = store.load_metrics(dataset, source, end=train_end)
    templates = store.load_templates(dataset, source)
    baseline = fit_baseline(metrics_train, train_end=train_end, templates=templates)

    events_train = store.load_events(dataset, source, end=train_end)
    train_seqs = build_training_sequences(events_train, dataset=dataset, max_len=50)
    del events_train
    ngram = NGramModel(n=3, smoothing=0.01).fit(train_seqs)
    del train_seqs

    save_baseline(baseline, baseline_path)
    ngram.save(ngram_path)
    return baseline, ngram


def _cap_anomalies(anomalies: list[Anomaly], max_total: int = 300) -> list[Anomaly]:
    """Keep top anomalies per (component, day) and cap total for multi-week full scans."""
    if len(anomalies) <= max_total:
        return anomalies

    # 1. Keep top-1 highest-scoring anomaly per (component, day)
    by_comp_day: dict[tuple[str, object], Anomaly] = {}
    for anom in anomalies:
        day_key = (anom.component, _to_utc_datetime(anom.window_start).date())
        prev = by_comp_day.get(day_key)
        if prev is None or anom.score > prev.score:
            by_comp_day[day_key] = anom

    reduced = list(by_comp_day.values())
    if len(reduced) <= max_total:
        return reduced

    # 2. Still > max_total: allocate slots across detectors present, filling remaining by score
    by_det: dict[str, list[Anomaly]] = defaultdict(list)
    for anom in reduced:
        by_det[anom.detector.value].append(anom)
    for det_list in by_det.values():
        det_list.sort(key=lambda a: (-_SEVERITY_RANK.get(a.severity, 0), -a.score))

    selected: list[Anomaly] = []
    seen_ids: set[str] = set()
    per_det_quota = max(10, max_total // max(1, len(by_det)))
    for det_list in by_det.values():
        for anom in det_list[:per_det_quota]:
            if anom.anomaly_id not in seen_ids:
                selected.append(anom)
                seen_ids.add(anom.anomaly_id)

    if len(selected) < max_total:
        remaining = sorted(
            (a for a in reduced if a.anomaly_id not in seen_ids),
            key=lambda a: (-_SEVERITY_RANK.get(a.severity, 0), -a.score),
        )
        selected.extend(remaining[: max_total - len(selected)])

    return selected[:max_total]


def _dedupe_anomalies(anomalies: Iterable[Anomaly]) -> list[Anomaly]:
    """Keep highest-scoring anomaly per (component, window_start) and merge template_ids."""
    grouped: dict[tuple[str, datetime], list[Anomaly]] = defaultdict(list)
    for anom in anomalies:
        grouped[(anom.component, _to_utc_datetime(anom.window_start))].append(anom)

    deduped: list[Anomaly] = []
    for group in grouped.values():
        best = max(group, key=lambda a: a.score)
        merged_tids = list(dict.fromkeys(tid for a in group for tid in a.template_ids))
        if merged_tids != best.template_ids:
            best = best.model_copy(update={"template_ids": merged_tids})
        deduped.append(best)
    return deduped


def sentinel_scan(
    dataset: str,
    source: str,
    start: datetime,
    end: datetime,
    widen_minutes: int = 0,
) -> list[Anomaly]:
    """Run all Sentinel detectors over [start - widen_minutes, end), attach evidence, and rank."""
    scan_start = _to_utc_datetime(start) - timedelta(minutes=max(0, widen_minutes))
    scan_end = _to_utc_datetime(end)

    baseline, ngram = load_or_fit_models(dataset, source)
    metrics = store.load_metrics(dataset, source, start=scan_start, end=scan_end)
    events = store.load_events(dataset, source, start=scan_start, end=scan_end)

    raw_anomalies: list[Anomaly] = []
    raw_anomalies.extend(detect_rate_spikes(metrics, baseline))
    raw_anomalies.extend(detect_new_templates(events, baseline))
    raw_anomalies.extend(detect_sequence_surprise(events, ngram, threshold=ngram.threshold))

    if dataset == "bgl":
        raw_anomalies.extend(detect_corrected_error_trend(metrics, baseline))
    elif dataset == "openstack":
        raw_anomalies.extend(detect_latency_spikes(metrics, baseline))

    deduped = _cap_anomalies(_dedupe_anomalies(raw_anomalies), max_total=300)
    if not deduped:
        return []

    if events.empty:
        events_by_comp: dict[str, pd.DataFrame] = {}
        events_by_win: dict[tuple[str, datetime], pd.DataFrame] = {}
    else:
        from logpulse.config import WINDOW_BY_DATASET
        freq = WINDOW_BY_DATASET.get(dataset, "5min")
        ts_utc = pd.to_datetime(events["timestamp"], utc=True)
        ws_floor = ts_utc.dt.floor(freq)
        events_by_comp = {
            str(comp): grp for comp, grp in events.groupby("component", sort=False)
        }
        # Pre-index only windows that actually have anomalies
        wanted_keys = {
            (a.component, _to_utc_datetime(a.window_start))
            for a in deduped
            if (pd.Timestamp(a.window_end) - pd.Timestamp(a.window_start)) <= pd.Timedelta(freq)
        }
        events_by_win = {}
        if wanted_keys:
            comp_vals = events["component"].astype(str)
            # Filter down to only rows whose component appears in deduped before groupby
            wanted_comps = {k[0] for k in wanted_keys}
            sub = events.loc[comp_vals.isin(wanted_comps)]
            if not sub.empty:
                sub_ws = ws_floor.loc[sub.index]
                for (comp_v, ws_v), grp in sub.groupby([sub["component"].astype(str), sub_ws], sort=False):
                    key = (str(comp_v), _to_utc_datetime(ws_v))
                    if key in wanted_keys:
                        events_by_win[key] = grp

    enriched: list[Anomaly] = []
    for anom in deduped:
        win_key = (anom.component, _to_utc_datetime(anom.window_start))
        cand_events = events_by_win.get(win_key)
        if cand_events is None:
            cand_events = events_by_comp.get(anom.component, events.iloc[0:0])
        enriched.append(attach_evidence(anom, cand_events, k=5))

    enriched.sort(
        key=lambda a: (-_SEVERITY_RANK.get(a.severity, 0), -a.score, _to_utc_datetime(a.window_start))
    )
    return enriched


def run_sentinel(state: PipelineState) -> dict:
    """LangGraph node for Sentinel. Widens scan window on Skeptic retry."""
    try:
        dataset = state.get("dataset", "bgl")
        source = state.get("source", DEFAULT_SOURCE)
        retry_count = int(state.get("retry_count", 0))
        lookback = int(state.get("lookback_minutes", LOOKBACK_MINUTES.get(dataset, 60)))
        widen_minutes = retry_count * lookback

        window_start = state.get("window_start")
        window_end = state.get("window_end")
        if window_start is None or window_end is None:
            split = store.load_split(dataset, source)
            window_start = _to_utc_datetime(split["train_end"]) if window_start is None else window_start
            window_end = _to_utc_datetime(split["end"]) if window_end is None else window_end

        anomalies = sentinel_scan(
            dataset=dataset,
            source=source,
            start=_to_utc_datetime(window_start),
            end=_to_utc_datetime(window_end),
            widen_minutes=widen_minutes,
        )
        return {"anomalies": anomalies}
    except Exception as exc:
        return {"anomalies": [], "errors": [f"sentinel: {exc}"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sentinel anomaly detection scan.")
    parser.add_argument("--dataset", required=True, choices=["bgl", "openstack"])
    parser.add_argument("--source", default=DEFAULT_SOURCE, choices=["sample", "full"])
    parser.add_argument("--start", default=None, help="ISO start timestamp (defaults to split train_end)")
    parser.add_argument("--end", default=None, help="ISO end timestamp (defaults to split end)")
    args = parser.parse_args()

    split = store.load_split(args.dataset, args.source)
    start = _to_utc_datetime(args.start or split["train_end"])
    end = _to_utc_datetime(args.end or split["end"])

    anomalies = sentinel_scan(args.dataset, args.source, start=start, end=end)
    out = save_models(output_path(args.dataset, args.source, "anomalies.json"), anomalies)

    by_detector = Counter(a.detector.value for a in anomalies)
    by_severity = Counter(a.severity.value for a in anomalies)
    print(f"Wrote {len(anomalies)} anomalies to {out}")
    print(f"  By detector: {dict(by_detector)}")
    print(f"  By severity: {dict(by_severity)}")


if __name__ == "__main__":
    main()
