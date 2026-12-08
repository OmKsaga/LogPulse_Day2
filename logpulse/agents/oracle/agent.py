"""Oracle agent node: incident correlation, root-cause ranking, and predictions (Person 3).

CLI usage::

    python -m logpulse.agents.oracle.agent --dataset bgl --source sample
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
from importlib import import_module
import os
from typing import Any, Optional

import pandas as pd
from pydantic import BaseModel

from logpulse.agents.oracle import root_cause as rc_mod
from logpulse.agents.oracle.correlation import group_into_incidents, incident_edges
from logpulse.agents.oracle.root_cause import EvidenceGraph, rank_root_causes
from logpulse.agents.oracle.timeline import build_timeline
from logpulse.config import DATASETS, DEFAULT_SOURCE, SOURCES, output_path, processed_path
from logpulse.contracts import (
    LEAKY_COLUMNS,
    Anomaly,
    CorrelatedIncident,
    PipelineState,
    Prediction,
    TrialResult,
    Verdict,
)
from logpulse.data import store
from logpulse.io import load_json, load_models, save_models


# Person 2's failure prediction hook (D3 / D5), with graceful pre-merge fallback
try:
    from logpulse.agents.oracle.prediction import predict_failures
except ImportError:

    def predict_failures(*args: Any, **kwargs: Any) -> list[Prediction]:
        return []


def _utc_dt(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _safe_load_events(dataset: str, source: str, start: datetime, end: datetime) -> pd.DataFrame:
    try:
        df = store.load_events(dataset, source, start=_utc_dt(start), end=_utc_dt(end))
    except (FileNotFoundError, OSError, ValueError):
        return pd.DataFrame()
    leaky = [c for c in LEAKY_COLUMNS if c in df.columns]
    return df.drop(columns=leaky) if leaky else df


def _top_root_score(inc: CorrelatedIncident) -> float:
    return float(inc.root_causes[0].score) if inc.root_causes else 0.0


def _correlate_with_context(
    dataset: str,
    source: str,
    confirmed: list[Anomaly],
    all_anomalies: Optional[list[Anomaly]] = None,
) -> tuple[list[CorrelatedIncident], dict[str, tuple[list[Anomaly], pd.DataFrame]]]:
    """Internal helper returning correlated incidents plus per-incident ``(anomalies, events)``."""
    if not confirmed:
        return [], {}

    incidents = group_into_incidents(confirmed, dataset=dataset)
    pool = list(all_anomalies) if all_anomalies else list(confirmed)
    anom_by_id: dict[str, Anomaly] = {a.anomaly_id: a for a in pool}
    for anom in confirmed:
        anom_by_id.setdefault(anom.anomaly_id, anom)

    enriched: list[CorrelatedIncident] = []
    ctx_by_inc: dict[str, tuple[list[Anomaly], pd.DataFrame]] = {}

    for inc in incidents:
        inc_anoms = [anom_by_id[aid] for aid in inc.anomaly_ids if aid in anom_by_id]
        graph, edges = incident_edges(inc, dataset, source, anomalies=inc_anoms)

        # Include any upstream/downstream components uncovered by request tracing
        merged_comps = list(
            dict.fromkeys(
                [
                    *inc.components,
                    *(node for edge in edges for node in (edge.source, edge.target)),
                ]
            )
        )
        inc_events = _safe_load_events(dataset, source, inc.start, inc.end)
        inc_for_rank = inc.model_copy(update={"components": merged_comps, "edges": edges})
        roots = rank_root_causes(inc_for_rank, graph, inc_events, inc_anoms)
        timeline = build_timeline(inc_anoms, inc_events, predictions=None, max_log_items=20)

        populated = inc_for_rank.model_copy(
            update={
                "root_causes": roots,
                "timeline": timeline,
            }
        )
        enriched.append(populated)
        ctx_by_inc[populated.incident_id] = (inc_anoms, inc_events)

    enriched.sort(
        key=lambda item: (-_top_root_score(item), _utc_dt(item.start), item.incident_id)
    )
    return enriched, ctx_by_inc


def oracle_correlate(
    dataset: str,
    source: str,
    confirmed: list[Anomaly],
    all_anomalies: Optional[list[Anomaly]] = None,
) -> list[CorrelatedIncident]:
    """Group confirmed anomalies into correlated incidents with edges, ranked roots, and timelines."""
    incidents, _ = _correlate_with_context(dataset, source, confirmed, all_anomalies)
    return incidents


def _oracle_llm_context():
    try:
        mod = import_module("logpulse.llm.client")
        ctx_fn = getattr(mod, "llm_agent", None)
        if callable(ctx_fn):
            return ctx_fn("oracle")
    except ModuleNotFoundError:
        pass
    return nullcontext()


def oracle_analyze(
    dataset: str,
    source: str,
    confirmed: list[Anomaly],
    as_of: datetime,
    all_anomalies: Optional[list[Anomaly]] = None,
    *,
    use_llm: bool = True,
) -> tuple[list[CorrelatedIncident], list[Prediction], list[EvidenceGraph]]:
    """Full Oracle pipeline: incident correlation + P2 failure predictions + evidence graphs."""
    as_of_utc = _utc_dt(as_of)
    incidents, ctx_by_inc = _correlate_with_context(dataset, source, confirmed, all_anomalies)

    try:
        predictions = list(predict_failures(dataset, source, as_of_utc, confirmed, incidents))
    except (FileNotFoundError, OSError, ValueError):
        predictions = []

    # Refresh incident timelines when predictions match the incident's components
    if predictions and incidents:
        updated_incidents: list[CorrelatedIncident] = []
        for inc in incidents:
            comp_set = set(inc.components)
            matching_preds = [
                p
                for p in predictions
                if p.component in comp_set or p.incident_id == inc.incident_id
            ]
            if matching_preds and inc.incident_id in ctx_by_inc:
                inc_anoms, inc_events = ctx_by_inc[inc.incident_id]
                new_tl = build_timeline(
                    inc_anoms, inc_events, predictions=matching_preds, max_log_items=20
                )
                inc = inc.model_copy(update={"timeline": new_tl})
            updated_incidents.append(inc)
        incidents = updated_incidents

    # Optional LLM root-cause explanation polish (Phase 7: top root cause of top 3 incidents, <= 3 calls)
    llm_active = use_llm and os.environ.get("LOGPULSE_LLM_MODE", "live").strip().lower() != "off"
    explain_rc_fn = getattr(rc_mod, "explain_root_cause_with_llm", None)
    if llm_active and callable(explain_rc_fn) and incidents:
        with _oracle_llm_context():
            polished: list[CorrelatedIncident] = []
            for idx, inc in enumerate(incidents):
                if idx < 3 and inc.root_causes:
                    inc_anoms = ctx_by_inc.get(inc.incident_id, ([], pd.DataFrame()))[0]
                    top_rc = explain_rc_fn(inc, inc.root_causes[0], anomalies=inc_anoms)
                    inc = inc.model_copy(
                        update={"root_causes": [top_rc, *inc.root_causes[1:]]}
                    )
                polished.append(inc)
            incidents = polished

    # Build evidence graphs once Phase 6 adds build_evidence_graph to root_cause.py
    build_eg_fn = getattr(rc_mod, "build_evidence_graph", None)
    evidence_graphs: list[EvidenceGraph] = []
    if callable(build_eg_fn):
        pool = list(all_anomalies) if all_anomalies else list(confirmed)
        for inc in incidents:
            comp_set = set(inc.components)
            matching_preds = [
                p
                for p in predictions
                if p.component in comp_set or p.incident_id == inc.incident_id
            ]
            evidence_graphs.append(build_eg_fn(inc, pool, predictions=matching_preds))

    incidents.sort(
        key=lambda item: (-_top_root_score(item), _utc_dt(item.start), item.incident_id)
    )
    return incidents, predictions, evidence_graphs


def run_oracle(state: PipelineState) -> dict:
    """LangGraph ``oracle`` node. Never raises into the graph."""
    try:
        dataset = state["dataset"]
        source = state.get("source", DEFAULT_SOURCE)
        confirmed = list(state.get("confirmed", []))
        all_anomalies = list(state.get("anomalies", confirmed))

        raw_as_of = state.get("window_end")
        if raw_as_of is not None:
            as_of = _utc_dt(raw_as_of)
        elif confirmed:
            as_of = max(_utc_dt(a.window_end) for a in confirmed)
        else:
            as_of = datetime.now(timezone.utc)

        incidents, predictions, evidence_graphs = oracle_analyze(
            dataset,
            source,
            confirmed,
            as_of,
            all_anomalies=all_anomalies,
        )
        return {
            "incidents": incidents,
            "predictions": predictions,
            "evidence_graphs": evidence_graphs,
        }
    except Exception as exc:
        return {
            "incidents": [],
            "predictions": [],
            "evidence_graphs": [],
            "errors": [f"oracle: {exc}"],
        }


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Oracle correlation, root-cause ranking, and predictions."
    )
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--source", choices=SOURCES, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Keep deterministic root-cause explanations even when LOGPULSE_LLM_MODE != off.",
    )
    args = parser.parse_args(argv)

    anomalies = load_models(output_path(args.dataset, args.source, "anomalies.json"), Anomaly)
    trials = load_models(output_path(args.dataset, args.source, "trials.json"), TrialResult)
    if trials:
        verdict_map = {t.anomaly_id: t.verdict for t in trials}
        confirmed = [a for a in anomalies if verdict_map.get(a.anomaly_id) == Verdict.CONFIRMED]
    else:
        confirmed = list(anomalies)

    split_file = processed_path(args.dataset, args.source, "split.json")
    if split_file.exists():
        split = load_json(split_file)
        as_of = (
            datetime.fromisoformat(split["end"])
            if isinstance(split, dict) and split.get("end")
            else datetime.now(timezone.utc)
        )
    elif anomalies:
        as_of = max(_utc_dt(a.window_end) for a in anomalies)
    else:
        as_of = datetime.now(timezone.utc)

    incidents, predictions, evidence_graphs = oracle_analyze(
        args.dataset,
        args.source,
        confirmed,
        as_of,
        all_anomalies=anomalies,
        use_llm=not args.no_llm,
    )

    inc_path = save_models(output_path(args.dataset, args.source, "incidents.json"), incidents)
    save_models(output_path(args.dataset, args.source, "evidence_graphs.json"), evidence_graphs)
    if predictions:
        save_models(output_path(args.dataset, args.source, "predictions.json"), predictions)

    top_summary = "none"
    if incidents and incidents[0].root_causes:
        rc0 = incidents[0].root_causes[0]
        top_summary = f"{rc0.component} (score={rc0.score:.2f})"
    print(
        f"[{args.dataset}/{args.source}] Oracle correlated {len(confirmed)} confirmed anomalies -> "
        f"{len(incidents)} incident(s), {len(predictions)} prediction(s), "
        f"{len(evidence_graphs)} evidence graph(s); top root: {top_summary} (saved to {inc_path})"
    )


if __name__ == "__main__":
    main()
