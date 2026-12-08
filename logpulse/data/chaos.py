"""Chaos test (Person 1, Day 2 Phase 8): plant a known precursor and check the Oracle forecasts the failure.

    python -m logpulse.data.chaos --dataset bgl --source sample -n 5      # -> outputs/sample/bgl/chaos.json

For each of the top ``n`` Failure DNA patterns (Person 2's ``failure_patterns.json``) we pick a random *quiet*
moment in the test period: a component with no ground-truth incident from ``lookback`` before to ``horizon``
after. We copy real log lines of each pattern step onto that component in the minutes before ``at`` (new
``event_id``s ``"{dataset}:chaos:{k}"``), then ask Person 2's ``predict_failures`` for a forecast at ``at``.
**Caught** = that component gets risk >= MEDIUM. A **control** run at the same moment without the injected lines
shows whether the component was flagged anyway (so a catch is not luck).

Injection works by wrapping ``store.load_events`` while the forecast runs, so the Oracle reads the planted lines
exactly as if they were in the logs. Nothing is written to the processed data. Ground truth is used only to
find quiet moments (evaluation, not detection).
"""
from __future__ import annotations

import argparse
import json
import random
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Callable, Iterator, Optional

import pandas as pd

from logpulse import config
from logpulse.config import LOOKBACK_MINUTES, output_path
from logpulse.contracts import Prediction, RiskLevel
from logpulse.data import store
from logpulse.data.day2_contracts import PREDICTION_HORIZON_MINUTES
from logpulse.data.evaluate import _ts
from logpulse.io import save_json

_LEVEL_RANK = {RiskLevel.LOW: 0, RiskLevel.MEDIUM: 1, RiskLevel.HIGH: 2}


def inject_precursor(events: pd.DataFrame, pattern_steps: list[str], at: datetime, component: str,
                     spacing_minutes: float = 5.0, *, examples: pd.DataFrame | None = None,
                     dataset: str | None = None, start_k: int = 0) -> pd.DataFrame:
    """``events`` plus one copied real line per step, on ``component``, ``spacing`` apart, the last one before ``at``.

    ``examples`` holds one real line per template (default: taken from ``events``); a step whose template has no
    example is skipped. Copies get ``event_id`` ``"{dataset}:chaos:{k}"`` and are not alerts.
    """
    pool = events if examples is None else examples
    firsts = pool.drop_duplicates("template_id")
    by_template = firsts.set_index(firsts["template_id"].astype(str))
    ds = dataset or (str(events["dataset"].iloc[0]) if len(events) else "chaos")
    at_ts = _ts(at)
    rows = []
    n = len(pattern_steps)
    for i, tpl in enumerate(pattern_steps):
        if tpl not in by_template.index:
            continue
        row = by_template.loc[tpl].to_dict()
        k = start_k + i
        row.update(event_id=f"{ds}:chaos:{k}", dataset=ds, component=component,
                   timestamp=at_ts - pd.Timedelta(minutes=spacing_minutes * (n - i)), is_alert=False, alert_type=None)
        if "location" in row:
            row["location"] = component
        if "line_no" in row:
            row["line_no"] = -1 - k
        rows.append(row)
    if not rows:
        return events.copy()
    planted = pd.DataFrame(rows, columns=events.columns if len(events.columns) else None)
    for col in ("component", "template_id", "dataset", "level"):
        if col in events.columns and isinstance(events[col].dtype, pd.CategoricalDtype):
            planted[col] = planted[col].astype(str)
            events = events.assign(**{col: events[col].astype(str)})
    out = pd.concat([events, planted], ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    return out.sort_values("timestamp", kind="stable").reset_index(drop=True)


@contextmanager
def planted_events(dataset: str, source: str, planted: pd.DataFrame) -> Iterator[None]:
    """While active, ``store.load_events(dataset, source, ...)`` also returns the planted rows in range."""
    original = store.load_events

    def load_events(ds, src=config.DEFAULT_SOURCE, start=None, end=None, components=None):
        real = original(ds, src, start, end, components)
        if ds != dataset or src != source or planted.empty:
            return real
        extra = planted
        ts = pd.to_datetime(extra["timestamp"], utc=True)
        mask = pd.Series(True, index=extra.index)
        if start is not None:
            mask &= ts >= _ts(start)
        if end is not None:
            mask &= ts < _ts(end)
        if components is not None:
            mask &= extra["component"].astype(str).isin([str(c) for c in components])
        extra = extra[mask]
        if extra.empty:
            return real
        real = real.assign(**{c: real[c].astype(str) for c in ("component", "template_id", "dataset", "level")
                              if c in real.columns and isinstance(real[c].dtype, pd.CategoricalDtype)})
        out = pd.concat([real, extra[real.columns]], ignore_index=True)
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
        return out.sort_values("timestamp", kind="stable").reset_index(drop=True)

    store.load_events = load_events
    try:
        yield
    finally:
        store.load_events = original


def _quiet_moment(rng: random.Random, components: list[str], incidents: pd.DataFrame, lo: pd.Timestamp,
                  hi: pd.Timestamp, before: timedelta, after: timedelta, tries: int = 200
                  ) -> Optional[tuple[str, pd.Timestamp]]:
    starts = pd.to_datetime(incidents["start_ts"], utc=True)
    comps = incidents["component"].astype(str)
    span = (hi - lo).total_seconds()
    for _ in range(tries):
        at = lo + pd.Timedelta(seconds=rng.uniform(0, span))
        comp = rng.choice(components)
        busy = (comps == comp) & (starts >= at - before) & (starts <= at + after)
        if not busy.any():
            return comp, at.floor("min")
    return None


def _flagged(preds: list[Prediction], component: str) -> tuple[float, str]:
    mine = [p for p in preds if str(p.component) == component]
    if not mine:
        return 0.0, RiskLevel.LOW.value
    best = max(mine, key=lambda p: p.risk_score)
    return round(best.risk_score, 4), RiskLevel(best.risk_level).value


def run_chaos_test(dataset: str, source: str, n: int = 5, seed: int = 7, *,
                   patterns: list | None = None, predict_fn: Callable | None = None,
                   write: bool = True) -> dict:
    """Inject the top ``n`` Failure DNA patterns at random quiet moments; report how many the Oracle forecast.

    ``patterns`` / ``predict_fn`` default to Person 2's ``load_patterns`` / ``predict_failures`` (tests pass fakes).
    Returns and writes ``{"injected", "caught", "control_flagged", "trials": [...], "notes": [...]}``.
    """
    result: dict = {"dataset": dataset, "source": source, "seed": seed, "injected": 0, "caught": 0,
                    "control_flagged": 0, "trials": [], "notes": []}
    if patterns is None or predict_fn is None:
        try:
            from logpulse.agents.oracle.patterns import load_patterns
            from logpulse.agents.oracle.prediction import predict_failures
        except ImportError as exc:
            result["notes"].append(f"Skipped: Person 2's prediction code is not merged here ({exc}).")
            if write:
                save_json(output_path(dataset, source, "chaos.json"), result)
            return result
        patterns = load_patterns(dataset, source) if patterns is None else patterns
        predict_fn = predict_failures if predict_fn is None else predict_fn
    if not patterns:
        result["notes"].append("Skipped: no failure_patterns.json (Person 2) to inject.")
        if write:
            save_json(output_path(dataset, source, "chaos.json"), result)
        return result

    rng = random.Random(seed)
    lookback = LOOKBACK_MINUTES[dataset]
    horizon = PREDICTION_HORIZON_MINUTES[dataset]
    split = store.load_split(dataset, source)
    lo = _ts(split["train_end"]) + pd.Timedelta(minutes=lookback)
    hi = _ts(split["end"]) - pd.Timedelta(minutes=horizon)
    all_events = store.load_events(dataset, source)
    examples = all_events.drop_duplicates("template_id")
    components = sorted(all_events["component"].astype(str).unique())
    incidents = store.load_incidents(dataset, source)

    for i, pat in enumerate(patterns[:n]):
        steps = [str(s) for s in pat.steps]
        moment = _quiet_moment(rng, components, incidents, lo, hi, timedelta(minutes=lookback),
                               timedelta(minutes=horizon))
        if moment is None:
            result["notes"].append(f"{pat.pattern_id}: no quiet moment found; not injected.")
            continue
        comp, at = moment
        spacing = min(5.0, lookback / (len(steps) + 1))
        empty = all_events.iloc[0:0]
        planted = inject_precursor(empty, steps, at.to_pydatetime(), comp, spacing, examples=examples,
                                   dataset=dataset, start_k=i * 100)
        if planted.empty:
            result["notes"].append(f"{pat.pattern_id}: no real example lines for its templates; not injected.")
            continue
        control_risk, control_level = _flagged(predict_fn(dataset, source, at.to_pydatetime(), []), comp)
        with planted_events(dataset, source, planted):
            risk, level = _flagged(predict_fn(dataset, source, at.to_pydatetime(), []), comp)
        caught = _LEVEL_RANK[RiskLevel(level)] >= 1
        control = _LEVEL_RANK[RiskLevel(control_level)] >= 1
        result["injected"] += 1
        result["caught"] += caught
        result["control_flagged"] += control
        result["trials"].append({
            "pattern_id": pat.pattern_id, "steps": steps, "component": comp, "at": at.isoformat(),
            "lines_planted": len(planted), "risk": risk, "risk_level": level, "caught": caught,
            "control_risk": control_risk, "control_level": control_level,
        })
    if result["control_flagged"]:
        result["notes"].append(f"{result['control_flagged']} chosen moment(s) were already flagged without "
                               "injection; those catches do not prove the pattern was recognised.")
    if write:
        save_json(output_path(dataset, source, "chaos.json"), result)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Plant Failure DNA precursors and check the Oracle forecasts them")
    ap.add_argument("--dataset", choices=config.DATASETS, default="bgl")
    ap.add_argument("--source", choices=config.SOURCES, default=config.DEFAULT_SOURCE)
    ap.add_argument("-n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    print(json.dumps(run_chaos_test(args.dataset, args.source, args.n, args.seed), indent=2, default=str))


if __name__ == "__main__":
    main()
