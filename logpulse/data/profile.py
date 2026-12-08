"""Dataset profile for the dashboard Overview page and the Day 1 checkpoint. Person 1, Phase 7.

    python -m logpulse.data.profile --dataset bgl --source full   # -> outputs/full/bgl/profile.json
    python -m logpulse.data.profile --dataset all --source full

Keys are fixed (Person 4's dashboard reads exactly these): dataset, source, n_events, start, end, days,
components, levels, sources, top_templates, alert_share, alert_types, incidents, events_per_day, notes.
"""
from __future__ import annotations

import argparse

import pandas as pd

from logpulse.config import DATASETS, SOURCES, output_path
from logpulse.data import store
from logpulse.data.split import count_by_period
from logpulse.io import save_json

LEVEL_ORDER = ("INFO", "WARNING", "ERROR", "FATAL")
TOP_TEMPLATES = 20


def _notes(dataset: str, source: str, ev: pd.DataFrame, inc: pd.DataFrame, periods: dict) -> list[str]:
    notes = []
    if source == "sample":
        notes.append("sample = contiguous slice: BGL week 2005-11-21..28, OpenStack openstack_abnormal.log "
                     "(the Loghub 2k files are too sparse for window metrics)")
    notes.append("template ids are numbered per build: do not mix ids between sample and full")
    if dataset == "bgl":
        notes.append("timestamps are UTC from unix_ts (full_time in the raw log is US Pacific local time)")
        notes.append("is_alert/alert_type are ground truth from the BGL label column: evaluation only")
        notes.append(f"incidents = alert lines per rack, split when quiet for more than 10 min; "
                     f"train {periods['train']}, test {periods['test']}")
    else:
        notes.append("4 labelled VM instances (anomaly_labels.txt); all failures are in openstack_abnormal.log")
        if periods["test"] == 0:
            notes.append("all labelled failures fall in the train period: use for the root-cause demo, not scoring")
        notes.append("request_id links nova-api and nova-compute lines; instance_id appears on nova-compute only")
    return notes


def dataset_profile(dataset: str, source: str) -> dict:
    """Profile dict built from the processed files (see module docstring for keys)."""
    ev = store.load_events(dataset, source)
    templates = store.load_templates(dataset, source)
    inc = store.load_incidents(dataset, source)
    split = store.load_split(dataset, source)
    periods = count_by_period(inc, split)
    start, end = ev["timestamp"].iloc[0], ev["timestamp"].iloc[-1]

    level = ev["level"].astype(str)
    comp = ev["component"].astype(str)
    bad = level.isin(["ERROR", "FATAL"])
    by_comp = pd.DataFrame({"component": comp, "bad": bad, "alert": ev["is_alert"]}).groupby("component")
    components = (pd.DataFrame({"events": by_comp.size(), "errors": by_comp["bad"].sum(), "alerts": by_comp["alert"].sum()})
                  .sort_values("events", ascending=False).reset_index())

    top = templates.sort_values(["count", "template_id"], ascending=[False, True]).head(TOP_TEMPLATES)
    day = ev["timestamp"].dt.floor("D")
    per_day = pd.DataFrame({"events": ev.groupby(day).size(), "alerts": ev["is_alert"].groupby(day).sum()})
    durations = (inc["end_ts"] - inc["start_ts"]).dt.total_seconds() / 60

    return {
        "dataset": dataset,
        "source": source,
        "n_events": int(len(ev)),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "days": round((end - start).total_seconds() / 86400, 1),
        "components": [{"component": r.component, "events": int(r.events), "errors": int(r.errors),
                        "alerts": int(r.alerts)} for r in components.itertuples(index=False)],
        "levels": {lv: int((level == lv).sum()) for lv in LEVEL_ORDER},
        "sources": {str(k): int(v) for k, v in ev["source"].astype(str).value_counts().items()},
        "top_templates": [{"template_id": r.template_id, "template": r.template, "count": int(r.count),
                           "dominant_level": r.dominant_level} for r in top.itertuples(index=False)],
        "alert_share": round(float(ev["is_alert"].mean()), 4),
        "alert_types": {str(k): int(v) for k, v in
                        ev.loc[ev["is_alert"], "alert_type"].astype(str).value_counts().items()},
        "incidents": {
            "total": int(len(inc)),
            "train": periods["train"],
            "test": periods["test"],
            "median_duration_min": round(float(durations.median()), 2) if len(inc) else 0.0,
        },
        "events_per_day": [{"date": d.strftime("%Y-%m-%d"), "events": int(r.events), "alerts": int(r.alerts)}
                           for d, r in per_day.iterrows()],
        "notes": _notes(dataset, source, ev, inc, periods),
    }


def write_profile(dataset: str, source: str) -> dict:
    profile = dataset_profile(dataset, source)
    save_json(output_path(dataset, source, "profile.json"), profile)
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Write outputs/{source}/{dataset}/profile.json")
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], required=True)
    parser.add_argument("--source", choices=SOURCES, required=True)
    args = parser.parse_args()
    for dataset in (DATASETS if args.dataset == "all" else (args.dataset,)):
        p = write_profile(dataset, args.source)
        print(f"[{dataset}/{args.source}] {p['n_events']:,} events, {p['days']} days, {len(p['components'])} components, "
              f"alert share {p['alert_share']}, incidents {p['incidents']} -> "
              f"{output_path(dataset, args.source, 'profile.json')}")


if __name__ == "__main__":
    main()
