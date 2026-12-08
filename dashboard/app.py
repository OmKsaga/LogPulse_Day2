"""Day 1 LogPulse dashboard backed by local pipeline artifacts."""
from __future__ import annotations

from pathlib import Path
from typing import TypeVar

import streamlit as st
from pydantic import BaseModel

from logpulse.config import DATASETS, DEFAULT_SOURCE, SOURCES, output_path
from logpulse.contracts import Anomaly, EarlyWarning, EvidenceRef, RouteDecision, TrialResult, Verdict
from logpulse.io import load_json, load_models
from logpulse.llm.redact import redact_evidence

Model = TypeVar("Model", bound=BaseModel)
DATASET_NAMES = {"bgl": "BGL", "openstack": "OpenStack"}
VERDICT_COLORS = {
    Verdict.DISMISSED: "green",
    Verdict.NEEDS_MORE_EVIDENCE: "orange",
    Verdict.CONFIRMED: "red",
}


def _read_models(path: Path, model: type[Model]) -> list[Model] | None:
    if not path.is_file():
        st.info(f"Waiting for {path.name}. Run the corresponding pipeline stage first.")
        return None
    try:
        return load_models(path, model)
    except (OSError, ValueError, TypeError):
        st.error(f"Could not read {path.name}. Check the pipeline output against the shared contract.")
        return None


def _evidence(refs: list[EvidenceRef]) -> None:
    if not refs:
        st.caption("No evidence lines attached.")
    for ref in redact_evidence(refs):
        st.text(f"{ref.event_id} · {ref.timestamp.isoformat()} · {ref.component} · {ref.level}")
        st.code(ref.snippet, language="text")


def _overview(path: Path) -> None:
    try:
        profile = load_json(path)
    except FileNotFoundError:
        st.info("Waiting for profile.json. Build the dataset profile to see its coverage.")
        return
    except (OSError, ValueError):
        st.error("Could not read profile.json.")
        return
    if not isinstance(profile, dict):
        st.error("Expected a JSON object in profile.json.")
        return
    incidents = profile.get("incidents", {})
    event_count, coverage, labeled_incidents = st.columns(3)
    event_count.metric("Log events", f"{profile.get('n_events', 0):,}")
    coverage.metric("Days covered", f"{profile.get('days', 0):g}")
    labeled_incidents.metric("Labeled incidents", incidents.get("total", 0))
    if profile.get("start") and profile.get("end"):
        st.caption(f"{profile['start']}  →  {profile['end']}")

    st.subheader("Events per day")
    if daily := profile.get("events_per_day"):
        st.line_chart(daily, x="date", y="events")
    else:
        st.caption("No daily event counts in this profile.")

    levels, components = st.columns(2)
    with levels:
        st.subheader("Log levels")
        if counts := profile.get("levels"):
            st.dataframe([{"Level": level, "Events": count} for level, count in counts.items()],
                         hide_index=True)
    with components:
        st.subheader("Top components")
        if rows := profile.get("components"):
            st.dataframe(sorted(rows, key=lambda row: row["events"], reverse=True)[:10],
                         hide_index=True)

    st.subheader("Top log templates")
    if templates := profile.get("top_templates"):
        st.dataframe(templates, hide_index=True)
    for note in profile.get("notes", []):
        st.caption(note)


def _anomalies(path: Path) -> None:
    items = _read_models(path, Anomaly)
    if items is None:
        return
    if not items:
        st.caption("No anomalies in this result.")
        return
    st.dataframe([
        {"Severity": item.severity.value, "Component": item.component,
         "Detector": item.detector.value, "Summary": item.summary}
        for item in items
    ], hide_index=True)
    selected = st.selectbox(
        "Inspect anomaly evidence", range(len(items)),
        format_func=lambda index: f"{items[index].component} · {items[index].anomaly_id}",
    )
    item = items[selected]
    st.text(f"{item.window_start.isoformat()} → {item.window_end.isoformat()}")
    st.text(f"{item.metric_name}: observed {item.observed:g}, expected {item.expected:g}")
    _evidence(item.evidence)


def _trials(path: Path) -> None:
    items = _read_models(path, TrialResult)
    if items is None:
        return
    if not items:
        st.caption("No trials in this result.")
        return
    selected = st.selectbox(
        "Inspect trial", range(len(items)),
        format_func=lambda index: f"{items[index].verdict.value} · {items[index].anomaly_id}",
    )
    trial = items[selected]
    with st.container(border=True):
        label = trial.verdict.value.replace("_", " ").title()
        st.markdown(f":{VERDICT_COLORS[trial.verdict]}[**{label}**]")
        st.progress(min(1.0, max(0.0, trial.real_score)), text=f"Trial score {trial.real_score:.2f}")
        prosecution, defense = st.columns(2)
        with prosecution:
            st.subheader("Prosecution")
            for argument in trial.prosecution or ["No supporting arguments."]:
                st.text(argument)
        with defense:
            st.subheader("Defense")
            for argument in trial.defense or ["No opposing arguments."]:
                st.text(argument)
        st.text(trial.rationale)
        _evidence(trial.evidence)


def _early_warnings(path: Path) -> None:
    items = _read_models(path, EarlyWarning)
    if items is None:
        return
    if not items:
        st.caption("No early-warning signals in this result.")
        return
    st.dataframe([
        {"Signal": item.description, "Support": item.support, "Precision": f"{item.precision:.1%}",
         "Median lead time (min)": item.median_lead_minutes}
        for item in items
    ], hide_index=True)
    selected = st.selectbox("Inspect warning examples", range(len(items)),
                            format_func=lambda index: items[index].signal_id)
    _evidence(items[selected].examples)


def _agent_flow(path: Path) -> None:
    decisions = _read_models(path, RouteDecision)
    if decisions is None:
        return
    if not decisions:
        st.caption("No routing decisions in this result.")
        return
    st.text("Sentinel → Skeptic → Advisor")
    labels = {"sentinel": "Sentinel", "oracle": "Oracle", "end": "End"}
    for step, decision in enumerate(decisions, 1):
        st.text(f"{step}. {decision.at_node} → {labels.get(decision.next_node, decision.next_node)}")
        st.caption(decision.reason)


def main() -> None:
    st.set_page_config(page_title="LogPulse", layout="wide")
    st.title("LogPulse")
    with st.sidebar:
        dataset = st.selectbox("Dataset", DATASETS, format_func=DATASET_NAMES.__getitem__, key="dataset")
        source = st.selectbox("Source", SOURCES, index=SOURCES.index(DEFAULT_SOURCE)
                              if DEFAULT_SOURCE in SOURCES else 0)

    views = (
        ("Overview", "profile.json", _overview),
        ("Anomalies", "anomalies.json", _anomalies),
        ("On Trial", "trials.json", _trials),
        ("Early Warnings", "early_warnings.json", _early_warnings),
        ("Agent Flow", "route_log.json", _agent_flow),
    )
    for tab, (_, filename, render) in zip(st.tabs([name for name, _, _ in views]), views):
        with tab:
            render(output_path(dataset, source, filename))


if __name__ == "__main__":
    main()
