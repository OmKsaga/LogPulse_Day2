"""Skeptic agent node, batch review, verdict splitter, and CLI (Person 3).

CLI usage::

    python -m logpulse.agents.skeptic.agent --dataset bgl --source full
"""
from __future__ import annotations

import argparse
import os
from collections import Counter
from typing import Optional

import pandas as pd

from logpulse.agents.skeptic import trial as trial_mod
from logpulse.agents.skeptic.trial import TrialContext, build_trial_context, put_on_trial
from logpulse.config import (
    DATASETS,
    DEFAULT_SOURCE,
    LOOKBACK_MINUTES,
    SOURCES,
    output_path,
    processed_path,
)
from logpulse.contracts import Anomaly, PipelineState, Severity, TrialResult, Verdict
from logpulse.io import load_models, save_models

RETRY_DEFENSE_NOTE = "insufficient evidence after widening"
MAX_LLM_EXPLANATIONS = 20

_SEVERITY_RANK: dict[Severity, int] = {
    Severity.CRITICAL: 4,
    Severity.HIGH: 3,
    Severity.MEDIUM: 2,
    Severity.LOW: 1,
}


def _llm_enabled(use_llm: bool) -> bool:
    if not use_llm:
        return False
    mode = os.environ.get("LOGPULSE_LLM_MODE", "live").strip().lower()
    return mode != "off"


def _select_for_llm(
    anomalies: list[Anomaly],
    trials: list[TrialResult],
    limit: int = MAX_LLM_EXPLANATIONS,
) -> set[str]:
    """Pick up to ``limit`` CONFIRMED / NEEDS_MORE_EVIDENCE anomalies ordered by severity & score."""
    anom_by_id = {a.anomaly_id: a for a in anomalies}
    eligible: list[tuple[int, float, str]] = []
    for tr in trials:
        if tr.verdict not in (Verdict.CONFIRMED, Verdict.NEEDS_MORE_EVIDENCE):
            continue
        anom = anom_by_id.get(tr.anomaly_id)
        if anom is None:
            continue
        rank = _SEVERITY_RANK.get(anom.severity, 0)
        eligible.append((rank, float(anom.score), tr.anomaly_id))
    eligible.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return {aid for _, _, aid in eligible[:limit]}


def skeptic_review(
    anomalies: list[Anomaly],
    dataset: str,
    source: str,
    use_llm: bool = True,
    *,
    ctx: Optional[TrialContext] = None,
) -> list[TrialResult]:
    """Put every anomaly in ``anomalies`` on trial and return their ``TrialResult`` list."""
    if not anomalies:
        return []

    active_ctx = ctx if ctx is not None else build_trial_context(dataset, source, anomalies)
    results = [put_on_trial(anom, active_ctx) for anom in anomalies]

    explain_fn = getattr(trial_mod, "explain_with_llm", None)
    if callable(explain_fn) and _llm_enabled(use_llm):
        selected_ids = _select_for_llm(anomalies, results)
        anom_by_id = {a.anomaly_id: a for a in anomalies}
        updated: list[TrialResult] = []
        for res in results:
            if res.anomaly_id in selected_ids and res.anomaly_id in anom_by_id:
                updated.append(explain_fn(res, anom_by_id[res.anomaly_id]))
            else:
                updated.append(res)
        results = updated

    return results


def split_by_verdict(
    anomalies: list[Anomaly],
    trials: list[TrialResult],
) -> tuple[list[Anomaly], list[Anomaly], list[Anomaly]]:
    """Split ``anomalies`` into ``(confirmed, needs_evidence, dismissed)`` using ``trials``."""
    verdict_by_id = {t.anomaly_id: t.verdict for t in trials}
    confirmed: list[Anomaly] = []
    needs_evidence: list[Anomaly] = []
    dismissed: list[Anomaly] = []

    for anom in anomalies:
        verdict = verdict_by_id.get(anom.anomaly_id)
        if verdict == Verdict.CONFIRMED:
            confirmed.append(anom)
        elif verdict == Verdict.NEEDS_MORE_EVIDENCE:
            needs_evidence.append(anom)
        elif verdict == Verdict.DISMISSED:
            dismissed.append(anom)

    return confirmed, needs_evidence, dismissed


def _dismiss_after_retry(trial_result: TrialResult) -> TrialResult:
    """Convert an undecided post-retry ``TrialResult`` to ``DISMISSED``."""
    defense = list(trial_result.defense)
    if RETRY_DEFENSE_NOTE not in defense:
        defense.append(RETRY_DEFENSE_NOTE)
    rationale = (
        f"DISMISSED ({trial_result.real_score:.2f}): {RETRY_DEFENSE_NOTE}. "
        f"Prior assessment: {trial_result.rationale}"
    )
    return trial_result.model_copy(
        update={
            "verdict": Verdict.DISMISSED,
            "defense": defense,
            "rationale": rationale,
        }
    )


def run_skeptic(
    state: PipelineState,
    *,
    ctx: Optional[TrialContext] = None,
    use_llm: bool = True,
) -> dict:
    """LangGraph ``skeptic`` node.

    Returns ``{"trials": [...], "confirmed": [...], "needs_evidence": [...]}``.
    On retry (``state["retry_count"] > 0``):
    - Preserves already-decided ``CONFIRMED`` / ``DISMISSED`` trials from the previous pass.
    - Re-tries anomalies that were previously ``NEEDS_MORE_EVIDENCE`` (converting any still
      undecided after widening to ``DISMISSED`` with ``"insufficient evidence after widening"``).
    - Runs a normal first trial on any brand-new anomalies uncovered by Sentinel's widened
      scan (preserving ``NEEDS_MORE_EVIDENCE`` if a new anomaly comes back undecided).
    """
    dataset = state["dataset"]
    source = state.get("source", DEFAULT_SOURCE)
    anomalies = list(state.get("anomalies", []))
    retry_count = int(state.get("retry_count", 0))

    if retry_count <= 0:
        trials = skeptic_review(anomalies, dataset, source, use_llm=use_llm, ctx=ctx)
        confirmed, needs_evidence, _ = split_by_verdict(anomalies, trials)
        return {
            "trials": trials,
            "confirmed": confirmed,
            "needs_evidence": needs_evidence,
        }

    # Retry path (retry_count > 0)
    prior_trials = list(state.get("trials", []))
    prior_by_id = {t.anomaly_id: t for t in prior_trials}
    prev_needs_list = list(state.get("needs_evidence", []))
    prev_needs_ids = {a.anomaly_id for a in prev_needs_list} | {
        t.anomaly_id for t in prior_trials if t.verdict == Verdict.NEEDS_MORE_EVIDENCE
    }

    anom_by_id = {a.anomaly_id: a for a in anomalies}
    for a in state.get("confirmed", []):
        anom_by_id.setdefault(a.anomaly_id, a)
    for a in prev_needs_list:
        anom_by_id.setdefault(a.anomaly_id, a)

    new_ids = {a.anomaly_id for a in anomalies} - set(prior_by_id) - prev_needs_ids
    if not prior_by_id and not prev_needs_ids:
        # Standalone invocation with retry_count > 0 and no prior state populated
        target_anomalies = anomalies
        dismiss_if_undecided_ids = {a.anomaly_id for a in anomalies}
    else:
        ordered_prev_needs = [
            aid
            for aid in dict.fromkeys(
                [t.anomaly_id for t in prior_trials] + [a.anomaly_id for a in prev_needs_list]
            )
            if aid in prev_needs_ids and aid in anom_by_id
        ]
        target_anomalies = [anom_by_id[aid] for aid in ordered_prev_needs]
        target_anomalies += [anom_by_id[aid] for aid in sorted(new_ids)]
        dismiss_if_undecided_ids = prev_needs_ids

    retried_by_id: dict[str, TrialResult] = {}
    if target_anomalies:
        # Build context with the FULL widened ``anomalies`` so new neighbours can corroborate
        active_ctx = ctx if ctx is not None else build_trial_context(dataset, source, anomalies)
        if active_ctx.all_anomalies is not anomalies and anomalies:
            active_ctx = TrialContext(
                metrics=active_ctx.metrics,
                templates=active_ctx.templates,
                incidents_train=active_ctx.incidents_train,
                all_anomalies=anomalies,
                benign_templates=active_ctx.benign_templates,
                lookback_minutes=active_ctx.lookback_minutes,
                train_end=active_ctx.train_end,
                events_train=active_ctx.events_train,
                weights=active_ctx.weights,
            )
        retried_list = skeptic_review(
            target_anomalies, dataset, source, use_llm=use_llm, ctx=active_ctx
        )
        for tr in retried_list:
            if (
                tr.verdict == Verdict.NEEDS_MORE_EVIDENCE
                and tr.anomaly_id in dismiss_if_undecided_ids
            ):
                tr = _dismiss_after_retry(tr)
            retried_by_id[tr.anomaly_id] = tr

    trial_map = dict(prior_by_id)
    trial_map.update(retried_by_id)
    if anomalies:
        current_ids = list(dict.fromkeys(a.anomaly_id for a in anomalies))
    else:
        current_ids = list(dict.fromkeys(t.anomaly_id for t in prior_trials))
    merged_trials = [trial_map[aid] for aid in current_ids if aid in trial_map]

    tried_anomalies = [
        anom_by_id[t.anomaly_id] for t in merged_trials if t.anomaly_id in anom_by_id
    ]
    confirmed, needs_evidence, _ = split_by_verdict(tried_anomalies, merged_trials)
    return {
        "trials": merged_trials,
        "confirmed": confirmed,
        "needs_evidence": needs_evidence,
    }


# --------------------------------------------------------------------------------------
# Checkpoint reporting helper (evaluation / CLI summary only; never used in trial logic)
# --------------------------------------------------------------------------------------

def summarize_false_alarms_removed(
    anomalies: list[Anomaly],
    trials: list[TrialResult],
    incidents: pd.DataFrame,
    lookback_minutes: int,
) -> dict[str, float | int]:
    """Compute checkpoint summary stats for dismissed alerts (reporting only)."""
    total = len(trials)
    _, _, dismissed = split_by_verdict(anomalies, trials)
    n_dismissed = len(dismissed)
    if total == 0 or n_dismissed == 0:
        return {
            "total_anomalies": total,
            "dismissed_count": 0,
            "dismissed_share": 0.0,
            "true_false_alarm_count": 0,
            "true_false_alarm_share": 0.0,
        }

    inc_index = pd.DatetimeIndex([], tz="UTC")
    if not incidents.empty and "start_ts" in incidents.columns:
        inc_index = pd.DatetimeIndex(
            pd.to_datetime(incidents["start_ts"], utc=True).sort_values()
        )

    lookback = pd.Timedelta(minutes=lookback_minutes)
    no_incident = 0
    for anom in dismissed:
        ws = pd.Timestamp(anom.window_start)
        ws = ws.tz_localize("UTC") if ws.tzinfo is None else ws.tz_convert("UTC")
        if len(inc_index) == 0:
            no_incident += 1
            continue
        pos = int(inc_index.searchsorted(ws, side="left"))
        if not (pos < len(inc_index) and inc_index[pos] <= ws + lookback):
            no_incident += 1

    return {
        "total_anomalies": total,
        "dismissed_count": n_dismissed,
        "dismissed_share": round(n_dismissed / total, 4),
        "true_false_alarm_count": no_incident,
        "true_false_alarm_share": round(no_incident / n_dismissed, 4),
    }


# --------------------------------------------------------------------------------------
# CLI entry point
# --------------------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run the Skeptic agent on Sentinel's anomalies.json and write trials.json."
    )
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--source", choices=SOURCES, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable LLM explanation rewriting even when LOGPULSE_LLM_MODE != off.",
    )
    args = parser.parse_args(argv)

    anomalies_file = output_path(args.dataset, args.source, "anomalies.json")
    trials_file = output_path(args.dataset, args.source, "trials.json")

    anomalies = load_models(anomalies_file, Anomaly)
    trials = skeptic_review(
        anomalies,
        args.dataset,
        args.source,
        use_llm=not args.no_llm,
    )
    save_models(trials_file, trials)

    counts = Counter(t.verdict.value for t in trials)
    print(
        f"[{args.dataset}/{args.source}] Skeptic reviewed {len(trials)} anomalies -> "
        f"CONFIRMED={counts.get('CONFIRMED', 0)}, "
        f"NEEDS_MORE_EVIDENCE={counts.get('NEEDS_MORE_EVIDENCE', 0)}, "
        f"DISMISSED={counts.get('DISMISSED', 0)} "
        f"(saved to {trials_file})"
    )

    inc_file = processed_path(args.dataset, args.source, "incidents.parquet")
    if trials and inc_file.exists():
        incidents = pd.read_parquet(inc_file)
        stats = summarize_false_alarms_removed(
            anomalies,
            trials,
            incidents,
            int(LOOKBACK_MINUTES.get(args.dataset, 60)),
        )
        if int(stats["dismissed_count"]) > 0:
            d_pct = float(stats["dismissed_share"]) * 100.0
            fa_pct = float(stats["true_false_alarm_share"]) * 100.0
            print(
                f"Checkpoint sanity check: The Skeptic dismissed {d_pct:.1f}% of alerts "
                f"({stats['dismissed_count']}/{stats['total_anomalies']}), and {fa_pct:.1f}% "
                f"of those were indeed false alarms."
            )


if __name__ == "__main__":
    main()
