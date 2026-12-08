"""Evaluation and the scorecard (Person 1, Day 2 Phase 2 → D2).

Scores the agents against **test-period** ground-truth incidents (``start_ts >= train_end``). Ground truth
(``incidents.parquet``, built from the leaky alert columns) is used **only** here and in
``replay.select_demo_incident``: this is evaluation, never detection or prediction.

    python -m logpulse.data.evaluate --dataset bgl --source sample      # -> outputs/sample/bgl/scorecard.json

Definitions (same as person1_plan_day2.md Phase 2):

* A prediction **hits** if an incident on the **same component** starts in ``(as_of, as_of + horizon]``.
* precision = hits / predictions; recall = warned share = incidents with >= 1 hit before they start.
* lead time = ``incident start - earliest hitting as_of``, per warned incident.
* An anomaly is **real** if an incident on its component overlaps its window or starts within ``lookback``
  minutes after ``window_start``. Every Sentinel anomaly is an alert; after the Skeptic only the ones not
  DISMISSED reach a human.
* Interval coverage: share of hitting predictions with a TTF range whose actual lead falls inside it.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from statistics import median
from typing import Optional

import pandas as pd

from logpulse import config
from logpulse.config import LOOKBACK_MINUTES, OUTPUT_DIR, output_path
from logpulse.contracts import Anomaly, Prediction, RiskLevel, TrialResult, Verdict
from logpulse.data import store
from logpulse.data.day2_contracts import PREDICTION_HORIZON_MINUTES, Scorecard
from logpulse.io import load_models, save_json

_LEVEL_RANK = {RiskLevel.LOW: 0, RiskLevel.MEDIUM: 1, RiskLevel.HIGH: 2}


def _ts(t: datetime | str) -> pd.Timestamp:
    ts = pd.Timestamp(t)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _by_component(incidents: pd.DataFrame) -> dict[str, list[tuple[pd.Timestamp, pd.Timestamp, str]]]:
    """component -> sorted [(start, end, incident_id)]."""
    out: dict[str, list[tuple[pd.Timestamp, pd.Timestamp, str]]] = {}
    for r in incidents.itertuples(index=False):
        out.setdefault(str(r.component), []).append((_ts(r.start_ts), _ts(r.end_ts), str(r.incident_id)))
    for v in out.values():
        v.sort()
    return out


def test_incidents(dataset: str, source: str) -> pd.DataFrame:
    """Ground-truth incidents that start in the test period."""
    inc = store.load_incidents(dataset, source)
    train_end = _ts(store.load_split(dataset, source)["train_end"])
    return inc[pd.to_datetime(inc["start_ts"], utc=True) >= train_end].reset_index(drop=True)


def evaluate_predictions(predictions: list[Prediction], incidents: pd.DataFrame,
                         horizon_minutes: int, min_level: RiskLevel = RiskLevel.MEDIUM) -> dict:
    """Precision / recall / lead time of forecasts at or above ``min_level`` against ``incidents``."""
    horizon = pd.Timedelta(minutes=horizon_minutes)
    preds = [p for p in predictions if _LEVEL_RANK[RiskLevel(p.risk_level)] >= _LEVEL_RANK[min_level]]
    by_comp = _by_component(incidents)
    hits = 0
    first_hit: dict[str, pd.Timestamp] = {}                 # incident_id -> earliest hitting as_of
    for p in preds:
        as_of = _ts(p.as_of)
        hit = False
        for start, _end, iid in by_comp.get(str(p.component), []):
            if as_of < start <= as_of + horizon:
                hit = True
                if iid not in first_hit or as_of < first_hit[iid]:
                    first_hit[iid] = as_of
        hits += hit
    starts = {str(r.incident_id): _ts(r.start_ts) for r in incidents.itertuples(index=False)}
    leads = sorted(round((starts[i] - t).total_seconds() / 60, 2) for i, t in first_hit.items())
    n_inc = len(incidents)
    return {
        "n_predictions": len(preds),
        "true_positives": hits,
        "precision": round(hits / len(preds), 4) if preds else 0.0,
        "recall": round(len(first_hit) / n_inc, 4) if n_inc else 0.0,
        "warned_share": round(len(first_hit) / n_inc, 4) if n_inc else 0.0,
        "warned_incidents": len(first_hit),
        "incidents": n_inc,
        "median_lead_minutes": round(median(leads), 2) if leads else None,
        "lead_minutes": leads,
    }


def _is_real(a: Anomaly, by_comp: dict, lookback: pd.Timedelta) -> bool:
    ws, we = _ts(a.window_start), _ts(a.window_end)
    for start, end, _iid in by_comp.get(str(a.component), []):
        if ws <= start <= ws + lookback or (start < we and end >= ws):
            return True
    return False


def evaluate_trials(trials: list[TrialResult], anomalies: list[Anomaly], incidents: pd.DataFrame,
                    lookback_minutes: int) -> dict:
    """False alarms before (every Sentinel anomaly) and after the Skeptic (not DISMISSED)."""
    verdict = {t.anomaly_id: Verdict(t.verdict) for t in trials}
    by_comp = _by_component(incidents)
    lookback = pd.Timedelta(minutes=lookback_minutes)
    fa_before = fa_after = real = real_dismissed = 0
    for a in anomalies:
        dismissed = verdict.get(a.anomaly_id) == Verdict.DISMISSED
        if _is_real(a, by_comp, lookback):
            real += 1
            real_dismissed += dismissed
        else:
            fa_before += 1
            fa_after += not dismissed
    return {
        "sentinel_only_false_alarms": fa_before,
        "after_skeptic_false_alarms": fa_after,
        "false_alarm_reduction": round(1 - fa_after / fa_before, 4) if fa_before else 0.0,
        "real_dismissed": real_dismissed,
        "real_alerts": real,
        "total": len(anomalies),
    }


def evaluate_intervals(predictions: list[Prediction], incidents: pd.DataFrame, horizon_minutes: int) -> dict:
    """Share of hitting predictions whose TTF range contains the actual lead (to the first incident hit)."""
    horizon = pd.Timedelta(minutes=horizon_minutes)
    by_comp = _by_component(incidents)
    n = covered = 0
    for p in predictions:
        if p.ttf_lower_minutes is None or p.ttf_upper_minutes is None:
            continue
        as_of = _ts(p.as_of)
        nxt = next((s for s, _e, _i in by_comp.get(str(p.component), []) if as_of < s <= as_of + horizon), None)
        if nxt is None:
            continue
        lead = (nxt - as_of).total_seconds() / 60
        n += 1
        covered += p.ttf_lower_minutes <= lead <= p.ttf_upper_minutes
    return {"coverage": round(covered / n, 4) if n else None, "n": n}


def _baseline(dataset: str) -> tuple[Optional[float], Optional[float], Optional[str]]:
    """Day 1 'new event type' baseline lead time (BGL only; computed on the full dataset)."""
    path = OUTPUT_DIR / "baselines.json"
    if not path.exists():
        return None, None, "outputs/baselines.json missing: run `python -m logpulse.data.baselines`"
    b = json.loads(path.read_text(encoding="utf-8")).get(dataset, {}).get("new_event_lead_time")
    if not b:
        return None, None, f"no lead-time baseline for {dataset}"
    return b.get("median_lead_min"), b.get("warned_share"), None


def build_scorecard(dataset: str, source: str) -> Scorecard:
    """Score every agent output that exists; ``notes`` say what was missing. Writes ``scorecard.json``."""
    notes: list[str] = []
    horizon = PREDICTION_HORIZON_MINUTES[dataset]
    split = store.load_split(dataset, source)
    train_end = _ts(split["train_end"])
    incidents = test_incidents(dataset, source)

    preds_path = output_path(dataset, source, "backtest_predictions.json")
    preds = load_models(preds_path, Prediction)
    if preds:
        notes.append(f"Predictions: backtest_predictions.json ({len(preds)}), test period only.")
    else:
        preds = load_models(output_path(dataset, source, "predictions.json"), Prediction)
        notes.append("backtest_predictions.json missing (Person 2, D7): scored predictions.json instead"
                     + ("" if preds else ", which is also missing, so prediction metrics are 0") + ".")
    preds = [p for p in preds if _ts(p.as_of) >= train_end]
    pm = evaluate_predictions(preds, incidents, horizon)
    iv = evaluate_intervals(preds, incidents, horizon)

    anomalies = [a for a in load_models(output_path(dataset, source, "anomalies.json"), Anomaly)
                 if _ts(a.window_start) >= train_end]
    trials = load_models(output_path(dataset, source, "trials.json"), TrialResult)
    if not anomalies:
        notes.append("anomalies.json missing or empty in the test period: run `logpulse analyze`.")
    if not trials:
        notes.append("trials.json missing: false alarms after the Skeptic equal the Sentinel's.")
    tm = evaluate_trials(trials, anomalies, incidents, config.LOOKBACK_MINUTES[dataset])
    notes.append(f"False alarms: {tm['total']} test-period anomalies, {tm['real_alerts']} near a real incident "
                 f"(within {LOOKBACK_MINUTES[dataset]} min).")

    base_lead, base_warned, base_note = _baseline(dataset)
    if base_note:
        notes.append(base_note)
    else:
        notes.append("Baseline: Day 1 'new event type' detector, full dataset (outputs/baselines.json).")

    chaos_injected = chaos_caught = 0
    chaos_path = output_path(dataset, source, "chaos.json")
    if chaos_path.exists():
        chaos = json.loads(chaos_path.read_text(encoding="utf-8"))
        chaos_injected, chaos_caught = int(chaos.get("injected", 0)), int(chaos.get("caught", 0))

    card = Scorecard(
        dataset=dataset, source=source, incidents_in_test=len(incidents), predictions=pm["n_predictions"],
        precision=pm["precision"], recall=pm["recall"], median_lead_minutes=pm["median_lead_minutes"],
        warned_share=pm["warned_share"], baseline_median_lead_minutes=base_lead, baseline_warned_share=base_warned,
        false_alarms_sentinel_only=tm["sentinel_only_false_alarms"],
        false_alarms_after_skeptic=tm["after_skeptic_false_alarms"],
        false_alarm_reduction=tm["false_alarm_reduction"], real_alerts_dismissed=tm["real_dismissed"],
        interval_coverage=iv["coverage"], chaos_injected=chaos_injected, chaos_caught=chaos_caught, notes=notes,
    )
    save_json(output_path(dataset, source, "scorecard.json"), card.model_dump(mode="json"))
    return card


def main() -> None:
    ap = argparse.ArgumentParser(description="Build scorecard.json for one dataset")
    ap.add_argument("--dataset", choices=config.DATASETS, default="bgl")
    ap.add_argument("--source", choices=config.SOURCES, default=config.DEFAULT_SOURCE)
    args = ap.parse_args()
    card = build_scorecard(args.dataset, args.source)
    print(json.dumps(card.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
