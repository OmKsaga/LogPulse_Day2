"""Time-travel replay (Person 1, Day 2): pick the demo incident, then re-run the agents step by step on it.

    python -m logpulse.data.replay --dataset bgl --source sample --select-only   # -> demo_scenario.json
    python -m logpulse.data.replay --dataset bgl --source sample                  # -> demo_scenario.json + replay.json

``run_replay`` invokes the real monitoring graph at each step as if it were live at ``as_of`` (it only sees the
``lookback`` window ending at ``as_of``), with the LLM off unless asked. It never writes the live agent outputs
(anomalies.json, trials.json, ...): only ``replay.json``.

``select_demo_incident`` reads ground-truth incidents: allowed here because choosing *which* failure to replay is
evaluation, not detection. The agents never see this file's choice before they run.
"""
from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Callable, Iterator, Optional

import pandas as pd

from logpulse import config
from logpulse.config import output_path
from logpulse.contracts import Anomaly, EarlyWarning, Prediction, RiskLevel, TrialResult, Verdict
from logpulse.data import store
from logpulse.data.day2_contracts import REPLAY_STEP, DemoScenario, ReplayFrame
from logpulse.data.evaluate import _ts, test_incidents
from logpulse.io import load_json, load_models, save_json, save_models

PRECURSOR_WINDOW = (45, 15)        # look for a precursor 45..15 min before the incident starts
QUIET_BEFORE_MINUTES = 60          # no other incident on the component in the hour before


def _confirmed_before(anoms: list[Anomaly], component: str, lo: pd.Timestamp, hi: pd.Timestamp) -> list[Anomaly]:
    return [a for a in anoms if str(a.component) == component and lo <= _ts(a.window_start) <= hi]


def _warning_lines(dataset: str, source: str, templates: set[str], component: str,
                   lo: pd.Timestamp, hi: pd.Timestamp) -> int:
    if not templates:
        return 0
    ev = store.load_events(dataset, source, start=lo, end=hi, components=[component])
    return int(ev["template_id"].astype(str).isin(templates).sum())


def select_demo_incident(dataset: str = "bgl", source: str = "sample", minutes_before: int = 60,
                         write: bool = True) -> Optional[DemoScenario]:
    """Choose the test-period incident that best shows an early prediction; writes ``demo_scenario.json``.

    Rules: (1) a CONFIRMED anomaly or an early-warning template on the same component 45–15 min before it starts,
    (2) no other incident on that component in the 60 min before; among those, the most ``alert_count``.
    Fallback: the largest test incident. Returns ``None`` if the test period has no incidents.
    """
    inc = test_incidents(dataset, source)
    if inc.empty:
        return None
    inc = inc.assign(start_utc=pd.to_datetime(inc["start_ts"], utc=True)).sort_values(
        ["alert_count", "start_utc"], ascending=[False, True])

    trials = {t.anomaly_id: t for t in load_models(output_path(dataset, source, "trials.json"), TrialResult)}
    anomalies = load_models(output_path(dataset, source, "anomalies.json"), Anomaly)
    covered = (min(_ts(a.window_start) for a in anomalies), max(_ts(a.window_end) for a in anomalies)) if anomalies else None
    confirmed = [a for a in anomalies
                 if (t := trials.get(a.anomaly_id)) is not None and Verdict(t.verdict) == Verdict.CONFIRMED]
    warn_templates = {w.template_id for w in load_models(output_path(dataset, source, "early_warnings.json"),
                                                         EarlyWarning) if w.template_id}
    all_inc = store.load_incidents(dataset, source)
    all_starts = pd.to_datetime(all_inc["start_ts"], utc=True)

    chosen, reason = None, ""
    far, near = PRECURSOR_WINDOW
    quiet_rows = []
    for r in inc.itertuples(index=False):
        comp, start = str(r.component), r.start_utc
        quiet_lo = start - pd.Timedelta(minutes=QUIET_BEFORE_MINUTES)
        others = (all_inc["component"].astype(str) == comp) & (all_starts >= quiet_lo) & (all_starts < start)
        if others.any():
            continue
        quiet_rows.append(r)
        lo, hi = start - pd.Timedelta(minutes=far), start - pd.Timedelta(minutes=near)
        pre = _confirmed_before(confirmed, comp, lo, hi)
        lines = 0 if pre else _warning_lines(dataset, source, warn_templates, comp, lo, hi)
        if pre or lines:
            chosen = r
            what = (f"{len(pre)} confirmed anomal{'y' if len(pre) == 1 else 'ies'}" if pre
                    else f"{lines} early-warning log line{'s' if lines != 1 else ''}")
            reason = (f"Test-period incident on {comp} ({int(r.alert_count)} alert lines) with {what} on the same "
                      f"component {near}–{far} min before it started and no other incident there in the hour "
                      f"before: a visible precursor the agents can forecast from.")
            break
    if chosen is None and covered:
        # Fallback 1: a quiet incident whose whole replay window the agents have analysed, so frames are not empty.
        lo_ok, hi_ok = covered
        inside = [r for r in quiet_rows if r.start_utc - pd.Timedelta(minutes=minutes_before) >= lo_ok
                  and r.start_utc <= hi_ok]
        if inside:
            chosen = inside[0]
            reason = (f"No test-period incident had a confirmed precursor {near}–{far} min ahead yet; showing the "
                      f"largest quiet incident inside the analysed span ({chosen.component}, "
                      f"{int(chosen.alert_count)} alert lines). Re-run after `logpulse analyze` covers the test period.")
    if chosen is None:
        # Fallback 2: the largest test incident.
        chosen = next(inc.iloc[[0]].itertuples(index=False))
        reason = (f"No test-period incident had a confirmed precursor {near}–{far} min ahead; showing the largest "
                  f"test incident ({chosen.component}, {int(chosen.alert_count)} alert lines).")

    start = chosen.start_utc.to_pydatetime()
    scen = DemoScenario(
        dataset=dataset, source=source, incident_id=str(chosen.incident_id), component=str(chosen.component),
        incident_start=start, replay_start=start - timedelta(minutes=minutes_before),
        replay_end=start + timedelta(minutes=10), reason=reason,
    )
    if write:
        save_json(output_path(dataset, source, "demo_scenario.json"), scen.model_dump(mode="json"))
    return scen


# ---------------------------------------------------------------- Phase 6: replay engine

def iter_windows(dataset: str, source: str, start: datetime, end: datetime,
                 step: str | None = None) -> Iterator[tuple[datetime, datetime]]:
    """``(as_of - lookback, as_of)`` for each ``as_of`` from ``start + step`` to ``end`` (inclusive)."""
    del source  # same windows for both sources; kept for a uniform signature
    delta = pd.Timedelta(step or REPLAY_STEP[dataset]).to_pytimedelta()
    lookback = timedelta(minutes=config.LOOKBACK_MINUTES[dataset])
    as_of = start + delta
    while as_of <= end:
        yield as_of - lookback, as_of
        as_of += delta


@contextmanager
def _llm_mode(use_llm: bool) -> Iterator[None]:
    if use_llm:
        yield
        return
    old = os.environ.get("LOGPULSE_LLM_MODE")
    os.environ["LOGPULSE_LLM_MODE"] = "off"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("LOGPULSE_LLM_MODE", None)
        else:
            os.environ["LOGPULSE_LLM_MODE"] = old


_LEVEL_RANK = {RiskLevel.LOW: 0, RiskLevel.MEDIUM: 1, RiskLevel.HIGH: 2}


def _t_label(minutes: float) -> str:
    m = int(round(minutes))
    return f"T+{m}" if m >= 0 else f"T{m}"


def _range(p: Prediction) -> str:
    if p.ttf_lower_minutes is None or p.ttf_upper_minutes is None:
        return "time to failure unknown"
    return f"failure in {p.ttf_lower_minutes:.0f}–{p.ttf_upper_minutes:.0f} min"


def _frame(scen: DemoScenario, as_of: datetime, state: dict, first_warn: Optional[float]) -> ReplayFrame:
    comp = scen.component
    minutes = (pd.Timestamp(as_of) - pd.Timestamp(scen.incident_start)).total_seconds() / 60
    verdict = {t.anomaly_id: Verdict(t.verdict) for t in state.get("trials", [])}
    on_comp = [a for a in state.get("anomalies", []) if str(a.component) == comp]
    ids = [a.anomaly_id for a in on_comp]
    confirmed = [i for i in ids if verdict.get(i) == Verdict.CONFIRMED]
    dismissed = [i for i in ids if verdict.get(i) == Verdict.DISMISSED]
    preds = sorted(state.get("predictions", []), key=lambda p: -p.risk_score)
    top = preds[0] if preds else None
    mine = next((p for p in preds if str(p.component) == comp), None)
    visible_preds = preds[:5]
    if mine is not None and mine not in visible_preds:
        visible_preds[-1] = mine
    started = minutes >= 0
    t = _t_label(minutes)
    if started:
        headline = f"{t}: incident started on {comp}" + (
            f" — predicted {int(round(-first_warn))} minutes early" if first_warn is not None and first_warn < 0
            else " — no forecast before it started")
    elif mine is not None and _LEVEL_RANK[RiskLevel(mine.risk_level)] >= 1:
        dna = (f", failure DNA {mine.matched_pattern.steps_matched}/{len(mine.matched_pattern.steps)}"
               if mine.matched_pattern else "")
        headline = f"{t}: {comp} risk {mine.risk_score:.0%} ({RiskLevel(mine.risk_level).value}){dna}, {_range(mine)}"
    elif confirmed:
        headline = f"{t}: {len(confirmed)} confirmed anomal{'y' if len(confirmed) == 1 else 'ies'} on {comp}, no forecast yet"
    elif dismissed:
        headline = f"{t}: {len(dismissed)} spike(s) on {comp} dismissed by the Skeptic, forecast clear"
    else:
        headline = f"{t}: {comp} forecast clear"
    return ReplayFrame(
        dataset=scen.dataset, incident_id=scen.incident_id, as_of=as_of, minutes_to_incident=round(minutes, 2),
        anomaly_ids=ids, confirmed_ids=confirmed, dismissed_ids=dismissed, predictions=visible_preds,
        top_component=str(top.component) if top else None, top_risk=round(top.risk_score, 4) if top else 0.0,
        risk_level=RiskLevel(top.risk_level) if top else RiskLevel.LOW, incident_started=started, headline=headline,
    )


def _scenario_for(dataset: str, source: str, incident_id: str | None, minutes_before: int) -> DemoScenario:
    path = output_path(dataset, source, "demo_scenario.json")
    if incident_id is None and path.exists():
        return DemoScenario.model_validate(load_json(path))
    if incident_id is None:
        scen = select_demo_incident(dataset, source, minutes_before)
        if scen is None:
            raise ValueError(f"No test-period incident to replay for {dataset}/{source}")
        return scen
    inc = store.load_incidents(dataset, source)
    row = inc[inc["incident_id"].astype(str) == incident_id]
    if row.empty:
        raise ValueError(f"Unknown incident_id {incident_id!r} for {dataset}/{source}")
    r = row.iloc[0]
    start = _ts(r["start_ts"]).to_pydatetime()
    return DemoScenario(dataset=dataset, source=source, incident_id=incident_id, component=str(r["component"]),
                        incident_start=start, replay_start=start - timedelta(minutes=minutes_before),
                        replay_end=start + timedelta(minutes=10), reason="Chosen by incident_id.")


def run_replay(dataset: str, source: str, incident_id: str | None = None, *,
               minutes_before: int = 60, minutes_after: int = 10, step: str | None = None,
               use_llm: bool = False, graph_factory: Callable | None = None,
               on_frame: Callable[[ReplayFrame], None] | None = None) -> list[ReplayFrame]:
    """Re-run the monitoring graph at each step from ``incident_start - minutes_before`` to ``+ minutes_after``.

    The incident defaults to ``demo_scenario.json`` (selected first if missing). Writes ``replay.json`` only.
    ``graph_factory`` (default ``build_monitoring_graph``) exists for tests; ``on_frame`` streams progress.
    """
    from logpulse.graph.state import initial_state

    if graph_factory is None:
        from logpulse.graph.builder import build_monitoring_graph
        graph_factory = build_monitoring_graph
    scen = _scenario_for(dataset, source, incident_id, minutes_before)
    start = pd.Timestamp(scen.incident_start).to_pydatetime()
    graph = graph_factory()
    frames: list[ReplayFrame] = []
    first_warn: Optional[float] = None
    with _llm_mode(use_llm):
        for window_start, as_of in iter_windows(dataset, source, start - timedelta(minutes=minutes_before),
                                                start + timedelta(minutes=minutes_after), step):
            state = graph.invoke(initial_state(dataset, source, window_start, as_of))
            minutes = (as_of - start).total_seconds() / 60
            if first_warn is None and minutes < 0 and any(
                    str(p.component) == scen.component and _LEVEL_RANK[RiskLevel(p.risk_level)] >= 1
                    for p in state.get("predictions", [])):
                first_warn = minutes
            frame = _frame(scen, as_of, state, first_warn)
            frames.append(frame)
            if on_frame:
                on_frame(frame)
    save_models(output_path(dataset, source, "replay.json"), frames)
    return frames


def main() -> None:
    ap = argparse.ArgumentParser(description="Pick the demo incident and replay it step by step")
    ap.add_argument("--dataset", choices=config.DATASETS, default="bgl")
    ap.add_argument("--source", choices=config.SOURCES, default=config.DEFAULT_SOURCE)
    ap.add_argument("--incident-id", help="replay this ground-truth incident instead of the demo scenario")
    ap.add_argument("--minutes-before", type=int, default=60)
    ap.add_argument("--minutes-after", type=int, default=10)
    ap.add_argument("--step", help="e.g. 5min (default: REPLAY_STEP per dataset)")
    ap.add_argument("--use-llm", action="store_true", help="let agents call Gemini (off by default)")
    ap.add_argument("--select-only", action="store_true", help="only (re)write demo_scenario.json")
    args = ap.parse_args()
    if args.select_only:
        scen = select_demo_incident(args.dataset, args.source, args.minutes_before)
        print(json.dumps(scen.model_dump(mode="json") if scen else None, indent=2))
        return
    if args.incident_id is None:
        select_demo_incident(args.dataset, args.source, args.minutes_before)
    run_replay(args.dataset, args.source, args.incident_id, minutes_before=args.minutes_before,
               minutes_after=args.minutes_after, step=args.step, use_llm=args.use_llm,
               on_frame=lambda f: print(f"{f.as_of:%H:%M}  {f.headline}", flush=True))
    print(f"-> {output_path(args.dataset, args.source, 'replay.json')}")


if __name__ == "__main__":
    main()
