"""Compute Sentinel checkpoint metrics and write sentinel_summary.json (reporting only)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

from logpulse.agents.sentinel.agent import sentinel_scan
from logpulse.config import DEFAULT_SOURCE, LOOKBACK_MINUTES, output_path
from logpulse.contracts import Anomaly
from logpulse.data import store
from logpulse.io import load_models, save_json, save_models


def _to_utc_datetime(ts: object) -> datetime:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("UTC")
    else:
        parsed = parsed.tz_convert("UTC")
    return parsed.to_pydatetime()


def compute_sentinel_summary(
    dataset: str,
    source: str = DEFAULT_SOURCE,
    lookback_minutes: int | None = None,
) -> dict:
    """Summarize Sentinel anomalies and test-period incident lead time."""
    split = store.load_split(dataset, source)
    train_end = _to_utc_datetime(split["train_end"])
    end = _to_utc_datetime(split["end"])

    anomalies_file = output_path(dataset, source, "anomalies.json")
    if anomalies_file.exists():
        anomalies = load_models(anomalies_file, Anomaly)
    else:
        anomalies = sentinel_scan(dataset, source, start=train_end, end=end)
        save_models(anomalies_file, anomalies)

    incidents = store.load_incidents(dataset, source)
    if not incidents.empty:
        starts = pd.to_datetime(incidents["start_ts"], utc=True)
        test_incidents = incidents.loc[starts >= pd.Timestamp(train_end)].copy()
    else:
        test_incidents = incidents

    lookback = lookback_minutes if lookback_minutes is not None else LOOKBACK_MINUTES[dataset]
    lookback_sec = float(lookback * 60)

    anoms_by_comp: dict[str, list[datetime]] = defaultdict(list)
    for anom in anomalies:
        anoms_by_comp[anom.component].append(_to_utc_datetime(anom.window_start))

    preceded_count = 0
    first_leads_min: list[float] = []

    for row in test_incidents.itertuples(index=False):
        comp = str(getattr(row, "component"))
        inc_start = _to_utc_datetime(getattr(row, "start_ts"))
        comp_anoms = anoms_by_comp.get(comp, [])
        matching_leads = [
            (inc_start - ats).total_seconds() / 60.0
            for ats in comp_anoms
            if 0.0 <= (inc_start - ats).total_seconds() <= lookback_sec
        ]
        if matching_leads:
            preceded_count += 1
            first_leads_min.append(max(matching_leads))  # earliest anomaly = largest lead

    n_test_inc = int(len(test_incidents))
    pct_preceded = round((100.0 * preceded_count / n_test_inc), 2) if n_test_inc > 0 else 0.0
    median_lead = round(float(np.median(first_leads_min)), 2) if first_leads_min else None

    by_detector = dict(Counter(a.detector.value for a in anomalies))
    by_severity = dict(Counter(a.severity.value for a in anomalies))

    summary = {
        "dataset": dataset,
        "source": source,
        "lookback_minutes": lookback,
        "total_anomalies": len(anomalies),
        "anomalies_per_detector": by_detector,
        "anomalies_per_severity": by_severity,
        "all_anomalies_have_evidence": all(len(a.evidence) >= 1 for a in anomalies),
        "test_incidents": n_test_inc,
        "test_incidents_with_prior_anomaly": preceded_count,
        "pct_test_incidents_with_prior_anomaly": pct_preceded,
        "median_first_anomaly_lead_minutes": median_lead,
    }
    save_json(output_path(dataset, source, "sentinel_summary.json"), summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Sentinel checkpoint summary.")
    parser.add_argument("--dataset", required=True, choices=["bgl", "openstack"])
    parser.add_argument("--source", default=DEFAULT_SOURCE, choices=["sample", "full"])
    parser.add_argument("--lookback-minutes", type=int, default=None)
    args = parser.parse_args()

    summary = compute_sentinel_summary(
        args.dataset,
        args.source,
        lookback_minutes=args.lookback_minutes,
    )
    print(summary)


if __name__ == "__main__":
    main()
