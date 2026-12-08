"""Build an operator-readable Markdown report from saved pipeline outputs."""
from __future__ import annotations

import argparse
import os
import re
from collections.abc import Iterable
from datetime import datetime, timezone
from html import escape
from pathlib import Path

from dotenv import dotenv_values

from logpulse.agents.advisor import tools
from logpulse.agents.advisor.safety import sanitize_recommendation
from logpulse.config import DATASETS, LLM_MODE, ROOT_DIR, SOURCES, output_path
from logpulse.contracts import EvidenceRef, RouteDecision, Verdict
from logpulse.io import load_models
from logpulse.llm.redact import redact_evidence, redact_text


def _text(value: object) -> str:
    clean = escape(redact_text(" ".join(str(value).split())), quote=False)
    return re.sub(r"([\\\x60*_\[\]|~!#])", r"\\\1", clean)


def _range(lower: float | None, upper: float | None) -> str:
    if lower is None or upper is None:
        return "Unavailable"
    return f"{lower:g}–{upper:g} min"


def _number(value: float | None, *, percent: bool = False) -> str:
    if value is None:
        return "Unavailable"
    return f"{value:.1%}" if percent else f"{value:g} min"


def build_report(dataset: str, source: str, *, top: int = 10) -> str:
    if top < 0:
        raise ValueError("top must be nonnegative")
    anomalies = tools.get_anomalies(dataset, source)
    trials = {item.anomaly_id: item for item in tools.get_trials(dataset, source)}
    predictions = tools.get_predictions(dataset, source)
    warnings = tools.get_early_warnings(dataset, source)
    incidents = tools.get_incidents(dataset, source)
    health = tools.get_health(dataset, source)
    recommendations = [sanitize_recommendation(item) for item in tools.get_recommendations(dataset, source)]
    scorecard = tools.get_scorecard(dataset, source)
    routes = load_models(output_path(dataset, source, "route_log.json"), RouteDecision)
    refs: dict[str, EvidenceRef] = {}
    lines: list[str] = [f"# LogPulse report — {_text(dataset)} / {_text(source)}"]

    def section(title: str) -> None:
        lines.extend(("", f"## {title}", ""))

    def cite(evidence: Iterable[EvidenceRef]) -> None:
        ids = {}
        for ref in evidence:
            if ref.event_id.strip():
                refs.setdefault(ref.event_id, ref)
                ids.setdefault(ref.event_id, None)
        if ids:
            lines.append("\nEvidence: " + ", ".join(f"[{_text(event_id)}]" for event_id in ids))

    def empty(items: object) -> None:
        if not items:
            lines.append("No results available.")

    section("Summary")
    mode = os.environ.get("LOGPULSE_LLM_MODE") or dotenv_values(ROOT_DIR / ".env").get(
        "LOGPULSE_LLM_MODE"
    ) or LLM_MODE
    lines.extend((
        f"- Generated at {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- Configured LLM mode at generation: {_text(mode)}",
        f"- {len(anomalies)} anomalies, {len(trials)} trials, {len(incidents)} correlated incidents, "
        f"{len(predictions)} predictions, {len(recommendations)} recommendations",
    ))
    if anomalies:
        start = min(item.window_start for item in anomalies)
        end = max(item.window_end for item in anomalies)
        lines.append(f"- Saved anomaly window: {start.isoformat()} to {end.isoformat()}")
    else:
        lines.append("- Saved anomaly window: unavailable")
    route = " → ".join(_text(item.next_node) for item in routes)
    lines.append(f"- Advisor route: {route or 'unavailable'}")

    section("Service health")
    empty(health)
    if health:
        lines.extend(("| Component | Status | Risk | Time to failure |", "|---|---|---:|---|"))
        for item in sorted(health, key=lambda row: (-row.risk_score, row.component)):
            lines.append(f"| {_text(item.component)} | {_text(item.status)} | "
                         f"{item.risk_score:.0%} ({item.risk_level.value}) | "
                         f"{_range(item.ttf_lower_minutes, item.ttf_upper_minutes)} |")

    section("Predicted incidents")
    empty(predictions)
    for item in sorted(predictions, key=lambda row: -row.risk_score):
        lines.extend((
            f"### {_text(item.component)}", "",
            f"- Estimated risk: {item.risk_score:.0%} ({item.risk_level.value})",
            f"- Time-to-failure range: {_range(item.ttf_lower_minutes, item.ttf_upper_minutes)}",
            f"- {_text(item.explanation)}",
        ))
        if pattern := item.matched_pattern:
            lines.append(f"- Failure pattern {_text(pattern.pattern_id)}: "
                         f"{pattern.steps_matched}/{len(pattern.steps)} steps matched")
        cite(item.evidence)
        lines.append("")

    section("Root cause")
    empty(incidents)
    for item in incidents:
        lines.extend((f"### {_text(item.incident_id)}", "",
                      f"Components: {', '.join(map(_text, item.components)) or 'Unknown'}", ""))
        roots = sorted(item.root_causes, key=lambda root: -root.score)[:3]
        for root in roots:
            lines.append(f"- Likely cause {_text(root.component)} ({root.score:.2f}): {_text(root.explanation)}")
            cite(root.evidence)
            lines.append("")
        if item.edges:
            lines.append("Correlation edges:")
            for edge in item.edges:
                lines.append(f"- {_text(edge.source)} → {_text(edge.target)} "
                             f"({_text(edge.method)}, strength {edge.strength:.2f}, lag {edge.lag_seconds:g}s)")
        lines.append("")

    section("Recommended actions")
    empty(recommendations)
    for item in recommendations:
        lines.extend((f"### {_text(item.title)}", "", f"- {_text(item.rationale)}"))
        for step in item.steps:
            lines.append(f"- {_text(step)}")
        lines.extend((
            f"- Expected impact: {_text(item.expected_impact)}",
            f"- Playbook recovery estimate: {_number(item.expected_recovery_minutes)}",
            f"- Confidence: {item.confidence:.0%}",
            f"- Human approval required: {'Yes' if item.requires_human_approval else 'No'}",
        ))
        if item.blocked:
            lines.append(f"- Blocked: {_text(item.blocked_reason or 'Manual review required')}")
        cite(item.evidence)
        lines.append("")

    section("Detected anomalies")
    dismissed = sum(item.verdict == Verdict.DISMISSED for item in trials.values())
    lines.extend((f"Skeptic dismissed {dismissed} alerts.", ""))
    for item in sorted(anomalies, key=lambda row: -row.score)[:top]:
        trial = trials.get(item.anomaly_id)
        verdict = _text(trial.verdict.value) if trial else "Not reviewed"
        lines.append(f"- {_text(item.anomaly_id)} ({verdict}): {_text(item.summary)}")
        cite([*item.evidence, *(trial.evidence if trial else [])])
        lines.append("")
    if not anomalies:
        empty(anomalies)

    section("Early-warning signals")
    empty(warnings)
    for item in warnings:
        lines.append(f"- {_text(item.description)} | Support {item.support}, precision {item.precision:.1%}, "
                     f"median lead {_number(item.median_lead_minutes)}")
        cite(item.examples)
        lines.append("")

    if scorecard is not None:
        section("Scorecard")
        lines.extend((
            f"- Test incidents: {scorecard.incidents_in_test}",
            f"- Prediction precision: {scorecard.precision:.1%}",
            f"- Prediction recall: {scorecard.recall:.1%}",
            f"- Incidents warned in advance: {scorecard.warned_share:.1%}",
            f"- Median lead time: {_number(scorecard.median_lead_minutes)}",
            f"- False alarms: {scorecard.false_alarms_sentinel_only} before Skeptic, "
            f"{scorecard.false_alarms_after_skeptic} after ({scorecard.false_alarm_reduction:.1%} reduction)",
            f"- Real alerts dismissed: {scorecard.real_alerts_dismissed}",
            f"- Interval coverage: {_number(scorecard.interval_coverage, percent=True)}",
        ))
        lines.extend(f"- {_text(note)}" for note in scorecard.notes)

    section("Agent workflow")
    empty(routes)
    for step, item in enumerate(routes, 1):
        lines.append(f"{step}. {_text(item.at_node)} → {_text(item.next_node)}. {_text(item.reason)}")

    section("Evidence appendix")
    empty(refs)
    for ref in redact_evidence(list(refs.values())):
        lines.append(f"- [{_text(ref.event_id)}] {ref.timestamp.isoformat()} · {_text(ref.component)} · "
                     f"{_text(ref.level)} · {_text(ref.snippet)}")
    return "\n".join(lines).rstrip() + "\n"


def write_report(dataset: str, source: str) -> Path:
    markdown = build_report(dataset, source)
    path = output_path(dataset, source, "report.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--source", choices=SOURCES, required=True)
    args = parser.parse_args()
    print(write_report(args.dataset, args.source))


if __name__ == "__main__":
    main()
