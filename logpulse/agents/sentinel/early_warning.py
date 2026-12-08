"""Early-warning signal mining on the training period for Sentinel."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

from logpulse.agents.sentinel.agent import load_or_fit_models
from logpulse.agents.sentinel.detectors import (
    detect_corrected_error_trend,
    detect_latency_spikes,
    detect_new_templates,
    detect_rate_spikes,
    detect_sequence_surprise,
)
from logpulse.agents.sentinel.evidence import attach_evidence
from logpulse.config import DEFAULT_SOURCE, LOOKBACK_MINUTES, output_path
from logpulse.contracts import Anomaly, DetectorType, EarlyWarning, EvidenceRef
from logpulse.data import store
from logpulse.io import save_models


def _to_utc_datetime(ts: object) -> datetime:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("UTC")
    else:
        parsed = parsed.tz_convert("UTC")
    return parsed.to_pydatetime()


def _signal_key(anom: Anomaly) -> tuple[DetectorType, str | None, str | None]:
    if anom.detector == DetectorType.NEW_TEMPLATE and anom.template_ids:
        return (anom.detector, anom.template_ids[0], None)
    return (anom.detector, None, anom.metric_name)


def _format_signal_description(
    detector: DetectorType,
    template_id: str | None,
    metric_name: str | None,
    support: int,
    precision: float,
    median_lead: float,
) -> str:
    if detector == DetectorType.CORRECTED_ERROR_TREND:
        label = "Rising corrected memory errors on a rack"
    elif detector == DetectorType.ERROR_BURST:
        label = "Error-rate bursts"
    elif detector == DetectorType.SEQUENCE_SURPRISE:
        label = "Unusual log sequence patterns"
    elif detector == DetectorType.NEW_TEMPLATE:
        label = f"New log template {template_id or 'unknown'}"
    elif detector == DetectorType.LATENCY_SPIKE:
        label = f"Elevated {metric_name or 'latency'}"
    else:
        label = f"Spikes in {metric_name or 'events'}"

    return (
        f"{label} preceded {support} incidents; "
        f"{precision:.0%} of the time an incident followed, "
        f"median {median_lead:.0f} min later."
    )


def _compute_base_rate(
    metrics_train: pd.DataFrame,
    incidents_by_comp: dict[str, list[datetime]],
    lookback_seconds: float,
) -> float:
    if metrics_train.empty or not incidents_by_comp:
        return 0.0

    total = 0
    hits = 0
    for comp, grp in metrics_train.groupby("component", sort=False):
        inc_times = incidents_by_comp.get(str(comp), [])
        ws_list = pd.to_datetime(grp["window_start"], utc=True)
        total += len(ws_list)
        if not inc_times:
            continue
        for ws in ws_list:
            ws_dt = ws.to_pydatetime()
            if any(0.0 < (inc_ts - ws_dt).total_seconds() <= lookback_seconds for inc_ts in inc_times):
                hits += 1
    return float(hits / total) if total > 0 else 0.0


def find_early_warnings(
    dataset: str,
    source: str,
    lookback_minutes: int | None = None,
    min_support: int = 3,
) -> list[EarlyWarning]:
    """Identify Sentinel signals in the train period that reliably precede incidents."""
    split = store.load_split(dataset, source)
    start = _to_utc_datetime(split["start"])
    train_end = _to_utc_datetime(split["train_end"])

    incidents = store.load_incidents(dataset, source)
    if incidents.empty:
        return []

    inc_starts = pd.to_datetime(incidents["start_ts"], utc=True)
    incidents_train = incidents.loc[inc_starts < pd.Timestamp(train_end)].copy()
    if incidents_train.empty:
        return []

    metrics_train = store.load_metrics(dataset, source, start=start, end=train_end)
    events_train = store.load_events(dataset, source, start=start, end=train_end)
    if metrics_train.empty and events_train.empty:
        return []

    baseline, ngram = load_or_fit_models(dataset, source)

    candidates: list[Anomaly] = []
    if not metrics_train.empty:
        candidates.extend(detect_rate_spikes(metrics_train, baseline))
        if dataset == "bgl":
            candidates.extend(detect_corrected_error_trend(metrics_train, baseline))
        elif dataset == "openstack":
            candidates.extend(detect_latency_spikes(metrics_train, baseline))

    if not events_train.empty:
        candidates.extend(detect_new_templates(events_train, baseline))
        candidates.extend(detect_sequence_surprise(events_train, ngram, threshold=ngram.threshold))

    if not candidates:
        return []

    lookback = lookback_minutes if lookback_minutes is not None else LOOKBACK_MINUTES[dataset]
    lookback_seconds = float(lookback * 60)

    incidents_by_comp: dict[str, list[tuple[str, datetime]]] = defaultdict(list)
    incident_times_only: dict[str, list[datetime]] = defaultdict(list)
    for row in incidents_train.itertuples(index=False):
        comp_str = str(getattr(row, "component"))
        inc_id = str(getattr(row, "incident_id"))
        inc_ts = _to_utc_datetime(getattr(row, "start_ts"))
        incidents_by_comp[comp_str].append((inc_id, inc_ts))
        incident_times_only[comp_str].append(inc_ts)

    base_rate = _compute_base_rate(metrics_train, incident_times_only, lookback_seconds)

    by_signal: dict[tuple[DetectorType, str | None, str | None], list[Anomaly]] = defaultdict(list)
    for anom in candidates:
        by_signal[_signal_key(anom)].append(anom)

    events_by_comp = (
        {str(comp): grp for comp, grp in events_train.groupby("component", sort=False)}
        if not events_train.empty
        else {}
    )

    warnings: list[tuple[float, EarlyWarning]] = []
    for (detector, tpl_id, metric_name), occs in by_signal.items():
        preceded_leads: dict[str, float] = {}
        followed_occs: list[Anomaly] = []

        for anom in occs:
            comp_incs = incidents_by_comp.get(anom.component, [])
            if not comp_incs:
                continue
            anom_ts = _to_utc_datetime(anom.window_start)
            matched_any = False
            for inc_id, inc_ts in comp_incs:
                gap_sec = (inc_ts - anom_ts).total_seconds()
                if 0.0 < gap_sec <= lookback_seconds:
                    matched_any = True
                    gap_min = gap_sec / 60.0
                    # Keep the earliest warning per incident for lead time
                    if inc_id not in preceded_leads or gap_min > preceded_leads[inc_id]:
                        preceded_leads[inc_id] = gap_min
            if matched_any:
                followed_occs.append(anom)

        support = len(preceded_leads)
        if support < min_support:
            continue

        precision = float(len(followed_occs) / len(occs))
        if precision <= max(base_rate * 1.2, base_rate + 0.02):
            continue

        median_lead = float(np.median(list(preceded_leads.values())))
        key_part = tpl_id or metric_name or "signal"
        signal_id = f"{dataset}:{detector.value}:{key_part}"

        examples: list[EvidenceRef] = []
        for ex_anom in sorted(followed_occs, key=lambda a: -a.score):
            if len(examples) >= 3:
                break
            comp_ev = events_by_comp.get(ex_anom.component)
            if comp_ev is None or comp_ev.empty:
                continue
            attached = attach_evidence(ex_anom, comp_ev, k=1)
            examples.extend(attached.evidence)

        ew = EarlyWarning(
            signal_id=signal_id,
            dataset=dataset,
            detector=detector,
            template_id=tpl_id,
            metric_name=metric_name,
            support=support,
            precision=round(precision, 4),
            median_lead_minutes=round(median_lead, 1),
            description=_format_signal_description(
                detector, tpl_id, metric_name, support, precision, median_lead
            ),
            examples=examples[:3],
        )
        warnings.append((precision * support, ew))

    warnings.sort(key=lambda item: (-item[0], -item[1].support, item[1].signal_id))
    return [ew for _, ew in warnings]


def main() -> None:
    parser = argparse.ArgumentParser(description="Find early-warning signals in train period.")
    parser.add_argument("--dataset", required=True, choices=["bgl", "openstack"])
    parser.add_argument("--source", default=DEFAULT_SOURCE, choices=["sample", "full"])
    parser.add_argument("--lookback-minutes", type=int, default=None)
    parser.add_argument("--min-support", type=int, default=3)
    args = parser.parse_args()

    warnings = find_early_warnings(
        args.dataset,
        args.source,
        lookback_minutes=args.lookback_minutes,
        min_support=args.min_support,
    )
    out = save_models(output_path(args.dataset, args.source, "early_warnings.json"), warnings)
    print(f"Wrote {len(warnings)} early warnings to {out}")
    for ew in warnings[:10]:
        print(f"  - {ew.signal_id}: {ew.description}")


if __name__ == "__main__":
    main()
