"""Failure prediction v1 (risk + conformal TTF ranges + component health) for Oracle (Person 2, Day 2)."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta
from typing import Literal, Optional

import pandas as pd
import numpy as np
from pydantic import BaseModel, Field

from logpulse import config
from logpulse.agents.oracle.forecast import (
    TTFModel,
    build_features,
    build_ttf_model,
    load_ttf_model,
    predict_ttf,
)
from logpulse.agents.oracle.patterns import FailurePattern, load_patterns, match_patterns
from logpulse.agents.sentinel.agent import load_or_fit_models
from logpulse.agents.sentinel.baseline import Baseline
from logpulse.config import DEFAULT_SOURCE, LOOKBACK_MINUTES, output_path
from logpulse.contracts import (
    Anomaly,
    CorrelatedIncident,
    EarlyWarning,
    EvidenceRef,
    PatternMatch,
    Prediction,
    RiskLevel,
    Severity,
    TrialResult,
    Verdict,
)
from logpulse.data import store
from logpulse.io import load_models, save_models

try:
    from logpulse.contracts import ComponentHealth
except ImportError:
    class ComponentHealth(BaseModel):  # type: ignore[no-redef]
        """One component health tile for the dashboard; mirrored until D0 merges."""

        dataset: str
        component: str
        as_of: datetime
        status: Literal["healthy", "watch", "at_risk", "critical"]
        risk_score: float = Field(ge=0, le=1)
        risk_level: RiskLevel
        anomalies: int = 0
        confirmed: int = 0
        dismissed: int = 0
        prediction_id: Optional[str] = None
        ttf_lower_minutes: Optional[float] = None
        ttf_upper_minutes: Optional[float] = None
        summary: str


SEVERITY_WEIGHT: dict[Severity, float] = {
    Severity.CRITICAL: 0.30,
    Severity.HIGH: 0.20,
    Severity.MEDIUM: 0.10,
    Severity.LOW: 0.05,
}

_STATUS_RANK = {"critical": 4, "at_risk": 3, "watch": 2, "healthy": 1}
_DEFAULT_HORIZON_MINUTES = {"bgl": 60, "openstack": 10}


def _to_utc_datetime(ts: object) -> datetime:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("UTC")
    else:
        parsed = parsed.tz_convert("UTC")
    return parsed.to_pydatetime()


def _risk_level_for(score: float) -> RiskLevel:
    fn = getattr(config, "risk_level_for", None)
    if callable(fn):
        return fn(score)
    if score >= 0.66:
        return RiskLevel.HIGH
    return RiskLevel.MEDIUM if score >= 0.33 else RiskLevel.LOW


def _horizon_minutes(dataset: str) -> int:
    horizons = getattr(config, "PREDICTION_HORIZON_MINUTES", _DEFAULT_HORIZON_MINUTES)
    return int(horizons.get(dataset, 60))


def _warning_matches(warning: EarlyWarning, anomalies: list[Anomaly]) -> bool:
    for anom in anomalies:
        if warning.template_id is not None and warning.template_id in anom.template_ids:
            return True
        if (
            warning.metric_name is not None
            and anom.metric_name == warning.metric_name
            and anom.detector == warning.detector
        ):
            return True
    return False


def risk_from_signals(
    match: PatternMatch | None,
    confirmed: list[Anomaly],
    warnings: list[EarlyWarning],
) -> tuple[float, list[str]]:
    """Combine Failure DNA match, active early warnings, and confirmed anomalies via noisy-OR."""
    reasons: list[str] = []

    if match is not None and len(match.steps) > 0:
        p_pattern = max(
            0.0,
            min(1.0, float(match.historical_failure_rate) * match.steps_matched / len(match.steps)),
        )
        reasons.append(
            f"Failure DNA {match.pattern_id} {match.steps_matched}/{len(match.steps)} steps matched "
            f"(historically {match.historical_failure_rate:.0%} ended in failure)"
        )
    else:
        p_pattern = 0.0

    active_warnings = [w for w in warnings if _warning_matches(w, confirmed)]
    if active_warnings:
        best_w = max(active_warnings, key=lambda w: w.precision)
        p_warning = max(0.0, min(1.0, float(best_w.precision)))
        reasons.append(f"Early warning {best_w.signal_id} active ({p_warning:.0%} precision)")
    else:
        p_warning = 0.0

    p_anomaly = min(0.6, sum(SEVERITY_WEIGHT.get(a.severity, 0.05) for a in confirmed))
    if confirmed:
        sev_counts = Counter(a.severity.value for a in confirmed)
        top_sev = max(
            confirmed,
            key=lambda a: SEVERITY_WEIGHT.get(a.severity, 0.0),
        ).severity.value
        noun = "anomaly" if len(confirmed) == 1 else "anomalies"
        reasons.append(f"{len(confirmed)} confirmed {top_sev} {noun} ({dict(sev_counts)})")

    risk = 1.0 - (1.0 - p_pattern) * (1.0 - p_warning) * (1.0 - p_anomaly)
    risk = round(max(0.0, min(1.0, risk)), 4)
    return risk, reasons


def _collect_evidence(
    recent_events: pd.DataFrame,
    matched_eids: list[str],
    comp_confirmed: list[Anomaly],
    source: str,
    max_items: int = 5,
) -> list[EvidenceRef]:
    refs: list[EvidenceRef] = []
    seen_ids: set[str] = set()

    if matched_eids:
        matched_rows = (
            recent_events.loc[recent_events["event_id"].isin(matched_eids)]
            if not recent_events.empty and "event_id" in recent_events.columns
            else pd.DataFrame()
        )
        if matched_rows.empty:
            matched_rows = store.get_events_by_ids(matched_eids, source=source)
        if not matched_rows.empty:
            for ref in store.to_evidence(matched_rows, max_items=max_items):
                if ref.event_id not in seen_ids:
                    refs.append(ref)
                    seen_ids.add(ref.event_id)

    if len(refs) < max_items and comp_confirmed:
        for anom in sorted(comp_confirmed, key=lambda a: -a.score):
            for ref in anom.evidence:
                if ref.event_id not in seen_ids:
                    refs.append(ref)
                    seen_ids.add(ref.event_id)
                if len(refs) >= max_items:
                    break
            if len(refs) >= max_items:
                break

    return refs[:max_items]


def _get_or_build_ttf_model(dataset: str, source: str, as_of: datetime) -> tuple[TTFModel, Baseline, pd.DataFrame]:
    ttf_model = load_ttf_model(dataset, source)
    if ttf_model is None:
        try:
            ttf_model = build_ttf_model(dataset, source)
        except FileNotFoundError:
            alpha = float(getattr(config, "TTF_ALPHA", 0.1))
            ttf_model = TTFModel(
                model=None,
                feature_names=(),
                q_hat=15.0,
                alpha=alpha,
                calibration_coverage=0.0,
                n_train=0,
                fallback_quantiles=(5.0, 15.0, 30.0),
            )

    try:
        baseline, _ = load_or_fit_models(dataset, source)
    except FileNotFoundError:
        baseline = Baseline(dataset=dataset, train_end=as_of)

    lookback = LOOKBACK_MINUTES[dataset]
    try:
        metrics_win = store.load_metrics(
            dataset,
            source,
            start=as_of - timedelta(minutes=lookback),
            end=as_of,
        )
    except FileNotFoundError:
        metrics_win = pd.DataFrame()

    return ttf_model, baseline, metrics_win


def _predict_failures_core(
    dataset: str,
    source: str,
    as_of_utc: datetime,
    confirmed: list[Anomaly],
    incidents: list[CorrelatedIncident] | None,
    recent_events: pd.DataFrame,
    metrics_win: pd.DataFrame,
    patterns: list[FailurePattern],
    pattern_by_id: dict[str, FailurePattern],
    warnings: list[EarlyWarning],
    ttf_model: TTFModel,
    baseline: Baseline,
    min_risk: float = 0.2,
    max_predictions: int = 10,
) -> list[Prediction]:
    matches = match_patterns(recent_events, patterns)
    match_map: dict[str, tuple[PatternMatch, list[str]]] = {
        comp: (pm, eids) for comp, pm, eids in matches
    }

    candidate_components: set[str] = {a.component for a in confirmed} | set(match_map.keys())
    if incidents:
        for inc in incidents:
            candidate_components.update(inc.components)

    if not candidate_components:
        return []

    interval_conf = round(1.0 - float(ttf_model.alpha), 4)
    predictions: list[Prediction] = []

    for comp in sorted(candidate_components):
        comp_confirmed = [a for a in confirmed if a.component == comp]
        match, matched_eids = match_map.get(comp, (None, []))

        risk, reasons = risk_from_signals(match, comp_confirmed, warnings)
        if risk < min_risk:
            continue

        risk_level = _risk_level_for(risk)
        inc_id: str | None = None
        if incidents:
            matching_incs = [inc for inc in incidents if comp in inc.components]
            if matching_incs:
                inc_id = max(matching_incs, key=lambda inc: _to_utc_datetime(inc.start)).incident_id

        active_warn_cnt = sum(
            1 for a in comp_confirmed if any(_warning_matches(w, [a]) for w in warnings)
        )
        matched_pat_obj = pattern_by_id.get(match.pattern_id) if match is not None else None
        feats = build_features(
            component=comp,
            as_of=as_of_utc,
            metrics=metrics_win,
            match=match,
            pattern=matched_pat_obj,
            active_warnings=active_warn_cnt,
            baseline=baseline,
        )
        ttf_pt, ttf_lo, ttf_hi = predict_ttf(ttf_model, feats)
        ttf_sentence = (
            f"Expected failure in {ttf_lo:.0f}-{ttf_hi:.0f} min ({interval_conf:.0%} range)"
        )

        evidence = _collect_evidence(
            recent_events=recent_events,
            matched_eids=matched_eids,
            comp_confirmed=comp_confirmed,
            source=source,
            max_items=5,
        )
        all_reasons = reasons + [ttf_sentence]
        explanation = f"{comp}: risk {risk:.0%} ({risk_level.value}). " + ". ".join(all_reasons) + "."

        predictions.append(
            Prediction(
                prediction_id=f"pred:{dataset}:{comp}:{as_of_utc:%Y%m%dT%H%M}",
                dataset=dataset,
                component=comp,
                as_of=as_of_utc,
                risk_score=risk,
                risk_level=risk_level,
                ttf_minutes=ttf_pt,
                ttf_lower_minutes=ttf_lo,
                ttf_upper_minutes=ttf_hi,
                interval_confidence=interval_conf,
                matched_pattern=match,
                incident_id=inc_id,
                explanation=explanation,
                evidence=evidence,
            )
        )

    predictions.sort(key=lambda p: (-p.risk_score, p.component))
    return predictions[:max_predictions]


def predict_failures(
    dataset: str,
    source: str,
    as_of: datetime,
    confirmed: list[Anomaly],
    incidents: list[CorrelatedIncident] | None = None,
    *,
    min_risk: float = 0.2,
    max_predictions: int = 10,
) -> list[Prediction]:
    """Predict component failures at ``as_of`` with risk score, conformal TTF range, and evidence."""
    as_of_utc = _to_utc_datetime(as_of)
    lookback = LOOKBACK_MINUTES[dataset]
    win_start = as_of_utc - timedelta(minutes=lookback)

    recent_events = store.load_events(dataset, source, start=win_start, end=as_of_utc)
    patterns = load_patterns(dataset, source)
    pattern_by_id: dict[str, FailurePattern] = {p.pattern_id: p for p in patterns}
    warnings = load_models(output_path(dataset, source, "early_warnings.json"), EarlyWarning)

    if not confirmed and recent_events.empty and not incidents:
        return []

    ttf_model, baseline, metrics_win = _get_or_build_ttf_model(dataset, source, as_of_utc)
    return _predict_failures_core(
        dataset=dataset,
        source=source,
        as_of_utc=as_of_utc,
        confirmed=confirmed,
        incidents=incidents,
        recent_events=recent_events,
        metrics_win=metrics_win,
        patterns=patterns,
        pattern_by_id=pattern_by_id,
        warnings=warnings,
        ttf_model=ttf_model,
        baseline=baseline,
        min_risk=min_risk,
        max_predictions=max_predictions,
    )


def component_health(
    dataset: str,
    source: str,
    as_of: datetime,
    anomalies: list[Anomaly],
    trials: list[TrialResult],
    predictions: list[Prediction],
) -> list[ComponentHealth]:
    """Build per-component health tiles for the last lookback window."""
    as_of_utc = _to_utc_datetime(as_of)
    lookback = LOOKBACK_MINUTES[dataset]
    horizon = _horizon_minutes(dataset)
    win_start = as_of_utc - timedelta(minutes=lookback)

    recent_anoms = [
        a for a in anomalies
        if _to_utc_datetime(a.window_end) >= win_start and _to_utc_datetime(a.window_start) <= as_of_utc
    ]

    trial_map = {t.anomaly_id: t for t in trials}
    pred_map: dict[str, Prediction] = {}
    for pred in predictions:
        prev = pred_map.get(pred.component)
        if prev is None or pred.risk_score > prev.risk_score:
            pred_map[pred.component] = pred

    active_components = {a.component for a in recent_anoms} | set(pred_map.keys())
    all_components = set(active_components)

    if len(all_components) < 12:
        try:
            metrics = store.load_metrics(dataset, source)
            if not metrics.empty and "component" in metrics.columns:
                known = sorted(metrics["component"].dropna().astype(str).unique().tolist())
                for comp in known:
                    if len(all_components) >= 12:
                        break
                    all_components.add(comp)
        except FileNotFoundError:
            pass

    tiles: list[ComponentHealth] = []
    for comp in sorted(all_components):
        comp_anoms = [a for a in recent_anoms if a.component == comp]
        n_anom = len(comp_anoms)
        n_conf = sum(
            1 for a in comp_anoms
            if trial_map.get(a.anomaly_id) is not None and trial_map[a.anomaly_id].verdict == Verdict.CONFIRMED
        )
        n_dism = sum(
            1 for a in comp_anoms
            if trial_map.get(a.anomaly_id) is not None and trial_map[a.anomaly_id].verdict == Verdict.DISMISSED
        )

        pred = pred_map.get(comp)
        risk = pred.risk_score if pred is not None else 0.0
        risk_level = pred.risk_level if pred is not None else _risk_level_for(risk)
        ttf_lo = pred.ttf_lower_minutes if pred is not None else None
        ttf_hi = pred.ttf_upper_minutes if pred is not None else None

        if pred is not None and risk >= 0.66 and ttf_hi is not None and ttf_hi <= horizon:
            status: Literal["healthy", "watch", "at_risk", "critical"] = "critical"
        elif risk >= 0.33:
            status = "at_risk"
        elif n_conf > 0 or risk >= 0.2:
            status = "watch"
        else:
            status = "healthy"

        parts: list[str] = []
        if n_conf > 0:
            parts.append(f"{n_conf} confirmed spike{'s' if n_conf != 1 else ''}")
        elif n_anom > 0:
            parts.append(f"{n_anom} anomal{'y' if n_anom == 1 else 'ies'} ({n_dism} dismissed)")
        if pred is not None and pred.matched_pattern is not None:
            pm = pred.matched_pattern
            parts.append(f"failure DNA {pm.steps_matched}/{len(pm.steps)}")
        if ttf_lo is not None and ttf_hi is not None:
            parts.append(f"failure in {ttf_lo:.0f}-{ttf_hi:.0f} min")
        summary = ", ".join(parts) if parts else "No recent anomalies or active failure risk"

        tiles.append(
            ComponentHealth(
                dataset=dataset,
                component=comp,
                as_of=as_of_utc,
                status=status,
                risk_score=risk,
                risk_level=risk_level,
                anomalies=n_anom,
                confirmed=n_conf,
                dismissed=n_dism,
                prediction_id=pred.prediction_id if pred is not None else None,
                ttf_lower_minutes=ttf_lo,
                ttf_upper_minutes=ttf_hi,
                summary=summary,
            )
        )

    tiles.sort(key=lambda t: (-_STATUS_RANK[t.status], -t.risk_score, t.component))
    return tiles


def backtest(
    dataset: str,
    source: str,
    start: datetime | None = None,
    end: datetime | None = None,
    step: str = "15min",
    chunk: str = "1D",
    *,
    min_risk: float = 0.2,
) -> list[Prediction]:
    """Run Sentinel -> Skeptic (LLM off) per chunk, then replay predict_failures every ``step``."""
    import gc

    from logpulse.agents.sentinel.agent import sentinel_scan
    from logpulse.agents.skeptic.agent import skeptic_review
    from logpulse.agents.skeptic.trial import build_trial_context

    split = store.load_split(dataset, source)
    start_utc = _to_utc_datetime(start or split["train_end"])
    end_utc = _to_utc_datetime(end or split["end"])

    lookback = LOOKBACK_MINUTES[dataset]
    lookback_td = timedelta(minutes=lookback)
    lookback_ns = int(lookback * 60 * 1_000_000_000)

    chunk_td = pd.Timedelta(chunk)
    step_td = pd.Timedelta(step)

    metrics_all = store.load_metrics(dataset, source, start=start_utc - lookback_td, end=end_utc)
    m_ts_ns_all = (
        pd.DatetimeIndex(pd.to_datetime(metrics_all["window_start"], utc=True)).as_unit("ns").asi8
        if not metrics_all.empty
        else np.empty(0, dtype=np.int64)
    )

    # 1. Build TrialContext once (using lean columns on huge datasets) and run Sentinel + Skeptic per chunk
    from logpulse.agents.skeptic.checks import build_benign_templates
    from logpulse.agents.skeptic.scoring import load_weights
    from logpulse.agents.skeptic.trial import TrialContext
    from logpulse.config import processed_path

    events_pq = processed_path(dataset, source, "events.parquet")
    if events_pq.exists() and events_pq.stat().st_size > 50 * 1024 * 1024:
        store.clear_cache()
        split_obj = store.load_split(dataset, source)
        t_end_ts = pd.Timestamp(_to_utc_datetime(split_obj["train_end"]))
        m_lean = store.load_metrics(dataset, source)
        for col in ("is_alert", "alert_type", "alert_count"):
            if col in m_lean.columns:
                m_lean = m_lean.drop(columns=[col])
        t_lean = store.load_templates(dataset, source)
        inc_lean = store.load_incidents(dataset, source)
        if not inc_lean.empty and "start_ts" in inc_lean.columns:
            inc_lean = inc_lean.loc[pd.to_datetime(inc_lean["start_ts"], utc=True) < t_end_ts].copy()
        if "alert_count" in inc_lean.columns:
            inc_lean = inc_lean.drop(columns=["alert_count"])
        ev_lean = pd.read_parquet(
            events_pq,
            columns=["timestamp", "template_id", "component"],
            filters=[("timestamp", "<", t_end_ts)],
        )
        benign_ids = build_benign_templates(
            ev_lean,
            t_lean,
            inc_lean,
            lookback,
            save_path=output_path(dataset, source, "benign_templates.json"),
            train_end=t_end_ts,
        )
        trial_ctx = TrialContext(
            metrics=m_lean,
            templates=t_lean,
            incidents_train=inc_lean,
            all_anomalies=[],
            benign_templates=set(benign_ids),
            lookback_minutes=lookback,
            train_end=t_end_ts,
            events_train=ev_lean,
            weights=load_weights(),
        )
    else:
        trial_ctx = build_trial_context(dataset, source, [])

    confirmed_all: list[Anomaly] = []

    cur = pd.Timestamp(start_utc)
    end_ts = pd.Timestamp(end_utc)
    while cur < end_ts:
        nxt = min(cur + chunk_td, end_ts)
        c_lo_ns = int(cur.value)
        c_hi_ns = int(nxt.value)
        has_m = len(m_ts_ns_all) > 0 and (
            m_ts_ns_all.searchsorted(c_hi_ns, side="left") > m_ts_ns_all.searchsorted(c_lo_ns, side="left")
        )
        if has_m or dataset == "openstack":
            chunk_anoms = sentinel_scan(dataset, source, start=cur.to_pydatetime(), end=nxt.to_pydatetime())
            if chunk_anoms:
                trial_ctx.all_anomalies = chunk_anoms
                trials = skeptic_review(chunk_anoms, dataset, source, use_llm=False, ctx=trial_ctx)
                confirmed_ids = {t.anomaly_id for t in trials if t.verdict == Verdict.CONFIRMED}
                confirmed_all.extend(a for a in chunk_anoms if a.anomaly_id in confirmed_ids)
        cur = nxt

    del trial_ctx
    gc.collect()

    confirmed_all.sort(key=lambda a: _to_utc_datetime(a.window_start))
    conf_ts_ns = np.array(
        [int(pd.Timestamp(_to_utc_datetime(a.window_start)).value) for a in confirmed_all],
        dtype=np.int64,
    )

    patterns = load_patterns(dataset, source)
    pattern_by_id: dict[str, FailurePattern] = {p.pattern_id: p for p in patterns}
    warnings = load_models(output_path(dataset, source, "early_warnings.json"), EarlyWarning)
    ttf_model, baseline, _ = _get_or_build_ttf_model(dataset, source, start_utc)

    # Filter events to pattern templates once for ultra-fast matching across replay steps
    pat_vocab = {t for p in patterns for t in p.steps}
    events_all = store.load_events(dataset, source, start=start_utc - lookback_td, end=end_utc)
    if not events_all.empty and pat_vocab:
        ev_pat = events_all.loc[events_all["template_id"].astype(str).isin(pat_vocab)].copy()
        ev_pat["timestamp"] = pd.to_datetime(ev_pat["timestamp"], utc=True)
        ev_pat = ev_pat.sort_values("timestamp")
        ev_pat_ts_ns = pd.DatetimeIndex(ev_pat["timestamp"]).as_unit("ns").asi8
    else:
        ev_pat = events_all.iloc[0:0]
        ev_pat_ts_ns = np.empty(0, dtype=np.int64)
    del events_all
    gc.collect()

    if not metrics_all.empty:
        m_sorted = metrics_all.copy()
        m_sorted["window_start"] = pd.to_datetime(m_sorted["window_start"], utc=True)
        m_sorted = m_sorted.sort_values("window_start")
        m_sorted_ts_ns = pd.DatetimeIndex(m_sorted["window_start"]).as_unit("ns").asi8
    else:
        m_sorted = metrics_all
        m_sorted_ts_ns = np.empty(0, dtype=np.int64)

    all_predictions: list[Prediction] = []
    as_of_ts = pd.Timestamp(start_utc)
    while as_of_ts <= end_ts:
        hi_ns = int(as_of_ts.value)
        lo_ns = hi_ns - lookback_ns

        c_lo = int(conf_ts_ns.searchsorted(lo_ns, side="left"))
        c_hi = int(conf_ts_ns.searchsorted(hi_ns, side="right"))
        e_lo = int(ev_pat_ts_ns.searchsorted(lo_ns, side="left"))
        e_hi = int(ev_pat_ts_ns.searchsorted(hi_ns, side="left"))

        if c_hi > c_lo or e_hi > e_lo:
            confirmed_up_to = confirmed_all[c_lo:c_hi]
            recent_ev = ev_pat.iloc[e_lo:e_hi]
            m_lo = int(m_sorted_ts_ns.searchsorted(lo_ns, side="left"))
            m_hi = int(m_sorted_ts_ns.searchsorted(hi_ns, side="left"))
            metrics_win = m_sorted.iloc[m_lo:m_hi]

            preds = _predict_failures_core(
                dataset=dataset,
                source=source,
                as_of_utc=as_of_ts.to_pydatetime(),
                confirmed=confirmed_up_to,
                incidents=None,
                recent_events=recent_ev,
                metrics_win=metrics_win,
                patterns=patterns,
                pattern_by_id=pattern_by_id,
                warnings=warnings,
                ttf_model=ttf_model,
                baseline=baseline,
                min_risk=min_risk,
                max_predictions=10,
            )
            all_predictions.extend(preds)

        as_of_ts += step_td

    save_models(output_path(dataset, source, "backtest_predictions.json"), all_predictions)
    return all_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Oracle failure predictions (v1) and component health.")
    parser.add_argument("--dataset", required=True, choices=["bgl", "openstack"])
    parser.add_argument("--source", default=DEFAULT_SOURCE, choices=["sample", "full"])
    parser.add_argument("--as-of", default=None, help="ISO timestamp (defaults to split end)")
    parser.add_argument("--start", default=None, help="Backtest start ISO timestamp")
    parser.add_argument("--end", default=None, help="Backtest end ISO timestamp")
    parser.add_argument("--save", action="store_true", help="Write predictions.json and health.json")
    parser.add_argument("--backtest", action="store_true", help="Run full test-period backtest -> backtest_predictions.json")
    parser.add_argument("--step", default="15min", help="Backtest replay step")
    parser.add_argument("--chunk", default="1D", help="Backtest Sentinel/Skeptic chunk size")
    args = parser.parse_args()

    if args.backtest:
        b_start = _to_utc_datetime(args.start) if args.start else None
        b_end = _to_utc_datetime(args.end) if args.end else None
        preds = backtest(args.dataset, args.source, start=b_start, end=b_end, step=args.step, chunk=args.chunk)
        print(
            f"Backtest wrote {len(preds)} predictions to "
            f"{output_path(args.dataset, args.source, 'backtest_predictions.json')}"
        )
        return

    split = store.load_split(args.dataset, args.source)
    as_of = _to_utc_datetime(args.as_of or split["end"])
    anoms = load_models(output_path(args.dataset, args.source, "anomalies.json"), Anomaly)
    trials = load_models(output_path(args.dataset, args.source, "trials.json"), TrialResult)

    # Filter to recent anomalies; use confirmed trials if available, else recent anomalies
    win_start = as_of - timedelta(minutes=LOOKBACK_MINUTES[args.dataset])
    recent_anoms = [
        a for a in anoms
        if _to_utc_datetime(a.window_end) >= win_start and _to_utc_datetime(a.window_start) <= as_of
    ]
    confirmed_ids = {t.anomaly_id for t in trials if t.verdict == Verdict.CONFIRMED}
    confirmed = [a for a in recent_anoms if a.anomaly_id in confirmed_ids] if confirmed_ids else recent_anoms

    preds = predict_failures(args.dataset, args.source, as_of=as_of, confirmed=confirmed)
    tiles = component_health(args.dataset, args.source, as_of=as_of, anomalies=recent_anoms, trials=trials, predictions=preds)

    if args.save:
        save_models(output_path(args.dataset, args.source, "predictions.json"), preds)
        save_models(output_path(args.dataset, args.source, "health.json"), tiles)

    print(f"Predicted {len(preds)} component failure risks and {len(tiles)} health tiles at {as_of.isoformat()}:")
    for p in preds:
        print(f"  {p.prediction_id}: {p.risk_level.value} ({p.risk_score:.2f}) -> {p.explanation}")
    for t in tiles[:5]:
        print(f"  [health] {t.component}: {t.status} (risk={t.risk_score:.2f}) — {t.summary}")


if __name__ == "__main__":
    main()
