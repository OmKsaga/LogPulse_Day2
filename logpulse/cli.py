"""Rich terminal interface for LogPulse (look and feel follows RecoverIT's ``recoverit/cli.py``).

    python -m logpulse status
    python -m logpulse build    --dataset all --source sample
    python -m logpulse analyze  --dataset bgl --source sample          # Sentinel -> Skeptic -> Advisor route
    python -m logpulse anomalies --dataset bgl --source sample --category error_spikes
    python -m logpulse show     <anomaly_id> --dataset bgl --source sample
    python -m logpulse warnings --dataset bgl --source sample
    python -m logpulse trace    --dataset openstack --source full       # Oracle request tracing
    python -m logpulse timeline --dataset bgl --source sample --anomaly <anomaly_id>
    python -m logpulse ask      "why did R03 spike?" --dataset bgl --source sample
    python -m logpulse incidents --dataset bgl --source sample          # Oracle: incidents + root cause
    python -m logpulse predict  --dataset bgl --source sample           # Oracle: risk, time to failure, health
    python -m logpulse recommend --dataset bgl --source sample          # Advisor: actions with evidence
    python -m logpulse replay   --dataset bgl --source sample           # time-travel replay of the demo incident
    python -m logpulse scorecard --dataset bgl --source sample          # LogPulse vs the existing-method baseline
    python -m logpulse report   --dataset bgl --source sample [--open]  # markdown report
    python -m logpulse profile | baselines | api | dashboard

Every command is a thin layer over the agents' own modules: nothing here re-implements detection,
trials or routing.
"""
from __future__ import annotations

import argparse
import importlib
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from rich.console import Console
from rich.padding import Padding
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from logpulse import config
from logpulse.config import DATASETS, DEFAULT_SOURCE, SOURCES, output_path, processed_path
from logpulse.contracts import (Anomaly, CorrelatedIncident, EarlyWarning, Prediction, Recommendation, RiskLevel,
                                RouteDecision, Severity, TrialResult, Verdict)
from logpulse.io import load_json, load_models, save_models

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

console = Console(legacy_windows=False, highlight=False)

# RecoverIT palette
TEAL, BLUE, GREEN, AMBER, RED, PURPLE = (f"color({n})" for n in (109, 110, 108, 179, 167, 139))

BANNER = f"""
[{TEAL}]──────────────────────────────────────────────────────────────[/{TEAL}]
[bold {TEAL}]  LogPulse  ·  Predictive Incident Intelligence[/bold {TEAL}]
[grey50]  v0.1.0  ·  Sentinel · Skeptic · Oracle · Advisor  ·  evidence-led log analysis[/grey50]
[{TEAL}]──────────────────────────────────────────────────────────────[/{TEAL}]
"""

SEVERITY_STYLE = {Severity.CRITICAL: f"bold {RED}", Severity.HIGH: AMBER, Severity.MEDIUM: BLUE, Severity.LOW: "grey62"}
VERDICT_STYLE = {Verdict.CONFIRMED: f"bold {RED}", Verdict.NEEDS_MORE_EVIDENCE: AMBER, Verdict.DISMISSED: GREEN}
SEVERITY_RANK = {Severity.CRITICAL: 4, Severity.HIGH: 3, Severity.MEDIUM: 2, Severity.LOW: 1}
RISK_STYLE = {RiskLevel.HIGH: f"bold {RED}", RiskLevel.MEDIUM: AMBER, RiskLevel.LOW: GREEN}
STATUS_STYLE = {"critical": f"bold {RED}", "at_risk": AMBER, "watch": BLUE, "healthy": GREEN}

# What the user asked to see, mapped onto Sentinel's detectors
CATEGORIES = {
    "error_spikes": "Error spikes",
    "volume_spikes": "Volume spikes",
    "unusual_patterns": "Unusual patterns",
    "hardware_trend": "Hardware degradation trend",
    "latency": "Latency / duration spikes",
}

STEP_STYLES = {
    "sentinel": ("SENTINEL", BLUE),
    "skeptic": ("SKEPTIC", PURPLE),
    "advisor_route": ("ADVISOR", TEAL),
    "oracle": ("ORACLE", AMBER),
    "advisor_recommend": ("ADVISOR", TEAL),
    "warnings": ("EARLY WARNING", GREEN),
    "data": ("DATA", TEAL),
    "warn": ("WARNING", RED),
}


# --------------------------------------------------------------------------- helpers

def render_banner() -> None:
    console.print(BANNER)


def step(kind: str, title: str, detail: str = "", output: str | None = None) -> None:
    """RecoverIT-style trace line: ``● title  LABEL`` + dim detail + optional bordered output."""
    label, style = STEP_STYLES.get(kind, ("STATUS", TEAL))
    heading = Text()
    heading.append("● ", style=style)
    heading.append(title, style="bold grey82")
    heading.append(f"  {label}", style=f"bold {style}")
    console.print(heading)
    if detail:
        console.print(Padding(Text(detail, style="grey62"), (0, 0, 0, 3)))
    if output:
        console.print(Padding(Panel(Text(output, style="grey74"), border_style=style, padding=(0, 1)), (0, 0, 1, 3)))


def error(message: str) -> None:
    console.print(f"[bold {RED}]Error:[/bold {RED}] {message}")


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


# (component, window_start) -> (event_count, error_count + fatal_count), filled by load_window_errors.
# Sentinel keeps one anomaly per component+window (the highest score), so an error spike that is also a
# volume spike arrives as rate_spike/event_count; the window's own error counts decide its category.
WINDOW_ERRORS: dict[tuple[str, datetime], tuple[int, int]] = {}


def load_window_errors(dataset: str, source: str, anomalies: list[Anomaly]) -> None:
    from logpulse.data import store
    if not anomalies:
        return
    start = min(a.window_start for a in anomalies)
    end = max(a.window_start for a in anomalies) + timedelta(seconds=1)
    m = store.load_metrics(dataset, source, start=start, end=end,
                           components=sorted({a.component for a in anomalies}))
    for r in m.itertuples(index=False):
        bad = int(r.error_count) + int(getattr(r, "fatal_count", 0))
        WINDOW_ERRORS[(str(r.component), r.window_start.to_pydatetime())] = (int(r.event_count), bad)


def window_errors(a: Anomaly) -> tuple[int, int] | None:
    return WINDOW_ERRORS.get((a.component, a.window_start.astimezone(timezone.utc)))


def category_of(a: Anomaly) -> str:
    d = a.detector.value
    if d == "error_burst" or (d == "rate_spike" and a.metric_name in ("error_count", "fatal_count")):
        return "error_spikes"
    if d == "rate_spike" and a.metric_name == "event_count":
        counts = window_errors(a)
        if counts and counts[1] >= 3 and counts[1] >= 0.5 * counts[0]:
            return "error_spikes"
    if d == "rate_spike":
        return "volume_spikes"
    if d in ("new_template", "sequence_surprise"):
        return "unusual_patterns"
    if d == "corrected_error_trend":
        return "hardware_trend"
    return "latency"


def fmt_ts(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def fmt_num(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:,.2f}".rstrip("0").rstrip(".")


def require_build(dataset: str, source: str) -> bool:
    if processed_path(dataset, source, "events.parquet").exists():
        return True
    error(f"no processed data for {dataset}/{source}. Run: python -m logpulse build --dataset {dataset} --source {source}")
    return False


def load_artifacts(dataset: str, source: str) -> tuple[list[Anomaly], dict[str, TrialResult], list[EarlyWarning]]:
    anomalies = load_models(output_path(dataset, source, "anomalies.json"), Anomaly)
    trials = {t.anomaly_id: t for t in load_models(output_path(dataset, source, "trials.json"), TrialResult)}
    warnings = load_models(output_path(dataset, source, "early_warnings.json"), EarlyWarning)
    return anomalies, trials, warnings


def optional(module: str, name: str):
    """A teammate's function if their module is merged yet, else None (the CLI then falls back)."""
    try:
        return getattr(importlib.import_module(module), name)
    except ModuleNotFoundError as exc:
        if exc.name and module.startswith(exc.name):
            return None
        raise
    except AttributeError:
        return None


def waiting(artifact: str, owner: str, dataset: str, source: str, then: str = "analyze") -> int:
    step("warn", f"No {artifact} yet for {dataset}/{source}",
         f"{artifact} is produced by {owner}. Once their code is merged, run: "
         f"python -m logpulse {then} --dataset {dataset} --source {source}")
    return 2


def ttf_text(lo: float | None, hi: float | None) -> str:
    if lo is None or hi is None:
        return "-"
    return f"{lo:.0f}–{hi:.0f} min"


def risk_text(score: float, level) -> Text:
    level = RiskLevel(level)
    return Text(f"{score:.0%} {level.value}", style=RISK_STYLE[level])


def redacted(evidence):
    from logpulse.llm.redact import redact_evidence
    return redact_evidence(list(evidence))


# --------------------------------------------------------------------------- renderers

def evidence_table(evidence, title: str = "Evidence (real log lines)") -> Table:
    t = Table(title=title, title_justify="left", title_style=f"bold {GREEN}", header_style=f"bold {BLUE}", expand=True)
    t.add_column("Event", style=TEAL, no_wrap=True)
    t.add_column("Time (UTC)", style="grey70", no_wrap=True)
    t.add_column("Component", style=GREEN, no_wrap=True)
    t.add_column("Level", no_wrap=True)
    t.add_column("Log line", style="white", overflow="fold")
    for e in redacted(evidence):
        lvl_style = RED if e.level in ("ERROR", "FATAL") else AMBER if e.level == "WARNING" else "grey62"
        t.add_row(e.event_id, fmt_ts(e.timestamp), e.component, Text(e.level, style=lvl_style), e.snippet)
    return t


def anomalies_table(anomalies: list[Anomaly], trials: dict[str, TrialResult], title: str) -> Table:
    t = Table(title=title, header_style=f"bold {BLUE}", expand=True)
    t.add_column("Window (UTC)", style=TEAL, no_wrap=True)
    t.add_column("Component", style=GREEN, no_wrap=True)
    t.add_column("Category", style=AMBER, no_wrap=True)
    t.add_column("Detector / metric", style="white")
    t.add_column("Observed vs typical", justify="right")
    t.add_column("Errors in window", justify="right", style=RED)
    t.add_column("Severity", no_wrap=True)
    t.add_column("Skeptic", no_wrap=True)
    for a in anomalies:
        tr = trials.get(a.anomaly_id)
        verdict = Text(tr.verdict.value if tr else "not tried", style=VERDICT_STYLE.get(tr.verdict, "grey50") if tr else "grey50")
        t.add_row(fmt_ts(a.window_start)[:16], a.component, CATEGORIES[category_of(a)],
                  f"{a.detector.value} · {a.metric_name}", f"{fmt_num(a.observed)} vs {fmt_num(a.expected)}",
                  "{1:,}/{0:,}".format(*window_errors(a)) if window_errors(a) else "-",
                  Text(a.severity.value, style=SEVERITY_STYLE[a.severity]), verdict)
    return t


def anomaly_card(a: Anomaly, tr: TrialResult | None) -> None:
    lines = Text()
    lines.append("Anomaly: ", style="bold"); lines.append(f"{a.anomaly_id}\n", style=TEAL)
    lines.append("What: ", style="bold"); lines.append(f"{a.summary}\n", style="white")
    lines.append("Category: ", style="bold"); lines.append(f"{CATEGORIES[category_of(a)]}  ", style=AMBER)
    lines.append("Detector: ", style="bold"); lines.append(f"{a.detector.value} ({a.metric_name})\n", style="white")
    lines.append("Window: ", style="bold"); lines.append(f"{fmt_ts(a.window_start)} → {fmt_ts(a.window_end)}\n", style="white")
    lines.append("Observed / typical / score: ", style="bold")
    lines.append(f"{fmt_num(a.observed)} / {fmt_num(a.expected)} / {a.score:.1f}\n", style="white")
    if window_errors(a):
        total, bad = window_errors(a)
        lines.append("ERROR+FATAL lines in window: ", style="bold"); lines.append(f"{bad:,} of {total:,}" + chr(10), style=RED)
    lines.append("Severity: ", style="bold"); lines.append(a.severity.value, style=SEVERITY_STYLE[a.severity])
    if a.template_ids:
        lines.append("\nTemplates: ", style="bold"); lines.append(", ".join(a.template_ids[:8]), style="grey62")
    console.print(Panel(lines, title=f"[bold]{a.component} · {a.detector.value}[/bold]", border_style=SEVERITY_STYLE[a.severity].split()[-1]))

    if tr:
        v = Text()
        v.append(f"{tr.verdict.value}", style=VERDICT_STYLE[tr.verdict])
        v.append(f"   confidence {tr.confidence:.0%} · real-score {tr.real_score:.2f}", style="grey70")
        v.append("   (LLM-written)" if tr.llm_used else "   (deterministic)", style="grey50")
        v.append(f"\n\n{tr.rationale}\n", style="grey85 italic")
        if tr.prosecution:
            v.append("\nProsecution (it is real):\n", style=f"bold {RED}")
            for p in tr.prosecution:
                v.append(f"  • {p}\n", style="white")
        if tr.defense:
            v.append("\nDefense (it is normal):\n", style=f"bold {GREEN}")
            for d in tr.defense:
                v.append(f"  • {d}\n", style="white")
        console.print(Padding(Panel(v, title="[bold]Skeptic trial[/bold]", title_align="left", border_style=PURPLE), (0, 0, 0, 3)))
        checks = Table(box=None, show_header=True, header_style=f"bold {PURPLE}", padding=(0, 2))
        checks.add_column("Check"); checks.add_column("Points to", no_wrap=True); checks.add_column("Weight", justify="right"); checks.add_column("Detail", style="grey70")
        for c in tr.checks:
            checks.add_row(c.name, Text("real" if c.points_to_real else "normal", style=RED if c.points_to_real else GREEN), f"{c.weight:.2f}", c.detail)
        console.print(Padding(checks, (0, 0, 1, 3)))
    if a.evidence:
        console.print(Padding(evidence_table(a.evidence), (0, 0, 1, 3)))


def warnings_table(warnings: list[EarlyWarning]) -> Table:
    t = Table(title="Early-warning signals (learned on the train period)", header_style=f"bold {BLUE}", expand=True)
    t.add_column("#", style="grey50", justify="right")
    t.add_column("Signal", style=TEAL)
    t.add_column("Detector", style=AMBER, no_wrap=True)
    t.add_column("Incidents preceded", justify="right")
    t.add_column("Precision", justify="right")
    t.add_column("Median lead", justify="right", style=GREEN)
    for i, w in enumerate(warnings, 1):
        t.add_row(str(i), w.description, w.detector.value, str(w.support), f"{w.precision:.0%}", f"{w.median_lead_minutes:.0f} min")
    return t


def warning_card(w: EarlyWarning, rank: int) -> None:
    body = Text()
    body.append(f"{w.description}\n\n", style="bold white")
    body.append("Signal id: ", style="dim"); body.append(f"{w.signal_id}\n", style=TEAL)
    body.append("Seen before ", style="dim"); body.append(f"{w.support}", style="bold")
    body.append(" train-period incidents · precision ", style="dim"); body.append(f"{w.precision:.0%}", style="bold")
    body.append(" · median lead ", style="dim"); body.append(f"{w.median_lead_minutes:.0f} min", style=f"bold {GREEN}")
    console.print(Panel(body, title=f"[bold]Early warning #{rank}[/bold]", border_style=GREEN))
    if w.examples:
        console.print(Padding(evidence_table(w.examples, "Example occurrences before past incidents"), (0, 0, 1, 3)))


def predictions_table(preds: list[Prediction], title: str = "Failure forecast (Oracle)") -> Table:
    t = Table(title=title, header_style=f"bold {BLUE}", expand=True)
    t.add_column("Component", style=GREEN, no_wrap=True)
    t.add_column("Risk", no_wrap=True)
    t.add_column("Failure in (90% range)", justify="right", no_wrap=True)
    t.add_column("Failure DNA", no_wrap=True)
    t.add_column("Why", style="grey74", overflow="fold")
    for p in sorted(preds, key=lambda p: -p.risk_score):
        dna = (f"{p.matched_pattern.steps_matched}/{len(p.matched_pattern.steps)} steps · "
               f"{p.matched_pattern.historical_failure_rate:.0%} failed" if p.matched_pattern else "-")
        t.add_row(p.component, risk_text(p.risk_score, p.risk_level), ttf_text(p.ttf_lower_minutes, p.ttf_upper_minutes),
                  dna, p.explanation)
    return t


def health_table(rows: list[dict]) -> Table:
    t = Table(title="Service health", header_style=f"bold {BLUE}", expand=True)
    t.add_column("Component", style=GREEN, no_wrap=True); t.add_column("Status", no_wrap=True)
    t.add_column("Risk", justify="right"); t.add_column("Anomalies (conf / dism)", justify="right")
    t.add_column("Failure window", justify="right", no_wrap=True); t.add_column("Summary", style="grey74", overflow="fold")
    order = {"critical": 0, "at_risk": 1, "watch": 2, "healthy": 3}
    for h in sorted(rows, key=lambda h: (order.get(h.get("status"), 9), -h.get("risk_score", 0))):
        status = str(h.get("status", "-"))
        t.add_row(str(h.get("component")), Text(status.replace("_", " "), style=STATUS_STYLE.get(status, "white")),
                  f"{h.get('risk_score', 0):.0%}",
                  f"{h.get('anomalies', 0)} ({h.get('confirmed', 0)} / {h.get('dismissed', 0)})",
                  ttf_text(h.get("ttf_lower_minutes"), h.get("ttf_upper_minutes")), str(h.get("summary", "")))
    return t


def incidents_table(incidents: list[CorrelatedIncident]) -> Table:
    t = Table(title="Correlated incidents (Oracle)", header_style=f"bold {BLUE}", expand=True)
    t.add_column("#", style="grey50", justify="right"); t.add_column("Window (UTC)", style=TEAL, no_wrap=True)
    t.add_column("Components", style=GREEN); t.add_column("Anomalies", justify="right")
    t.add_column("Most likely root cause", style=f"bold {RED}"); t.add_column("Spread", justify="right")
    for i, inc in enumerate(incidents, 1):
        comps = ", ".join(inc.components[:5]) + (f" +{len(inc.components) - 5}" if len(inc.components) > 5 else "")
        root = inc.root_causes[0] if inc.root_causes else None
        t.add_row(str(i), f"{fmt_ts(inc.start)[5:16]} → {fmt_ts(inc.end)[11:16]}", comps, str(len(inc.anomaly_ids)),
                  f"{root.component} ({root.score:.2f})" if root else "-", f"{len(inc.edges)} edges")
    return t


def incident_card(inc: CorrelatedIncident, rank: int) -> None:
    body = Text()
    body.append("Incident: ", style="bold"); body.append(f"{inc.incident_id}\n", style=TEAL)
    body.append("When: ", style="bold"); body.append(f"{fmt_ts(inc.start)} → {fmt_ts(inc.end)} UTC\n", style="white")
    body.append("Components: ", style="bold"); body.append(f"{', '.join(inc.components)}\n", style=GREEN)
    if inc.root_causes:
        body.append("\nRoot cause ranking\n", style=f"bold {RED}")
        for n, r in enumerate(inc.root_causes[:3], 1):
            body.append(f"  {n}. {r.component}  score {r.score:.2f}", style="bold white")
            body.append(f"  {r.explanation}\n", style="grey74")
    if inc.edges:
        body.append("\nHow it spread\n", style=f"bold {AMBER}")
        for e in inc.edges[:6]:
            body.append(f"  {e.source} → {e.target}", style="white")
            body.append(f"  lag {e.lag_seconds:.0f}s · strength {e.strength:.0%} · {e.method}\n", style="grey62")
    console.print(Panel(body, title=f"[bold]Incident #{rank}[/bold]", border_style=RED))
    if inc.root_causes and inc.root_causes[0].evidence:
        console.print(Padding(evidence_table(inc.root_causes[0].evidence, "Root-cause evidence"), (0, 0, 1, 3)))


def recommendation_card(r: Recommendation, target: str) -> None:
    body = Text()
    body.append(f"{r.title}\n", style="bold white")
    body.append("Target: ", style="dim"); body.append(f"{target}   ", style=GREEN)
    body.append("Risk: ", style="dim"); body.append(f"{RiskLevel(r.risk).value}   ", style=RISK_STYLE[RiskLevel(r.risk)])
    body.append("Confidence: ", style="dim"); body.append(f"{r.confidence:.0%}", style="bold")
    if r.expected_recovery_minutes is not None:
        body.append(f"   ~{r.expected_recovery_minutes:.0f} min to recover", style="grey62")
    body.append("\n")
    if r.blocked:
        body.append(f"\nBLOCKED: {r.blocked_reason}\n", style=f"bold {RED}")
    if r.requires_human_approval:
        body.append("Needs human approval before any step is taken.\n", style=AMBER)
    body.append("\nSteps\n", style=f"bold {TEAL}")
    for n, s_ in enumerate(r.steps, 1):
        body.append(f"  {n}. {s_}\n", style="white")
    body.append("\nExpected impact: ", style="bold"); body.append(f"{r.expected_impact}\n", style="grey85")
    body.append("Why: ", style="bold"); body.append(r.rationale, style="grey74 italic")
    console.print(Panel(body, title=f"[bold]Recommended action · {r.recommendation_id}[/bold]", border_style=TEAL))
    if r.evidence:
        console.print(Padding(evidence_table(r.evidence[:5]), (0, 0, 1, 3)))


# --------------------------------------------------------------------------- commands

def cmd_status(args) -> int:
    render_banner()
    from logpulse.graph import nodes, stubs
    from logpulse.llm.client import LLM_AGENTS, api_key_for

    t = Table(title="Processed data", header_style=f"bold {BLUE}")
    for col in ("Dataset", "Source", "Built", "Events", "Train end"):
        t.add_column(col)
    for source in SOURCES:
        for ds in DATASETS:
            built = processed_path(ds, source, "events.parquet").exists()
            split = load_json(processed_path(ds, source, "split.json")) if built else {}
            prof_path = output_path(ds, source, "profile.json")
            n = f"{load_json(prof_path)['n_events']:,}" if prof_path.exists() else "-"
            t.add_row(ds, source, Text("yes" if built else "no", style=GREEN if built else RED), n, str(split.get("train_end", "-"))[:19])
    console.print(t)

    a = Table(title="Agents in the LangGraph pipeline", header_style=f"bold {BLUE}")
    a.add_column("Agent"); a.add_column("Owner"); a.add_column("Bound to"); a.add_column("Uses Gemini")
    bound = {
        "Sentinel": (nodes.run_sentinel, stubs.stub_run_sentinel, "Person 2", "no (deterministic)"),
        "Skeptic": (nodes.run_skeptic, stubs.stub_run_skeptic, "Person 3", "yes: rewrites verdict text"),
        "Oracle": (nodes.run_oracle, stubs.stub_run_oracle, "Person 3 + 2", "no (Day 2)"),
        "Advisor": (nodes.advisor_recommend, stubs.stub_advisor_recommend, "Person 4", "yes: routes questions"),
    }
    for name, (fn, stub, owner, llm) in bound.items():
        real = fn is not stub
        a.add_row(name, owner, Text("implementation" if real else "stub (replays files)", style=GREEN if real else AMBER), llm)
    console.print(a)

    k = Table(title=f"Gemini keys (.env in {config.ROOT_DIR})", header_style=f"bold {BLUE}")
    k.add_column("Agent"); k.add_column("Key used"); k.add_column("Status")
    for agent in LLM_AGENTS:
        key, name = api_key_for(agent)
        k.add_row(agent, name or f"GEMINI_API_KEY_{agent.upper()} / GEMINI_API_KEY",
                  Text(f"set (…{key[-4:]})" if key else "not set", style=GREEN if key else "grey50"))
    console.print(k)
    from logpulse.config import GEMINI_MODEL, LLM_MODE
    console.print(f"[dim]LLM mode:[/dim] [bold]{LLM_MODE}[/bold]  [dim]model:[/dim] {GEMINI_MODEL}  "
                  f"[dim](LOGPULSE_LLM_MODE=live | recorded | off)[/dim]")
    return 0


def cmd_build(args) -> int:
    render_banner()
    from logpulse.data.build import build_dataset
    from logpulse.data.profile import write_profile
    from logpulse.data.validate import validate_build
    from logpulse.data import store
    for ds in (DATASETS if args.dataset == "all" else (args.dataset,)):
        step("data", f"Building {ds}/{args.source}", "parse → templates (Drain3) → metrics → incidents → split")
        t0 = time.perf_counter()
        with console.status(f"[{TEAL}]building {ds}…"):
            build_dataset(ds, args.source)
            store.clear_cache()
            problems = validate_build(ds, args.source)
            write_profile(ds, args.source)
        step("data", f"{ds}/{args.source} ready in {time.perf_counter() - t0:.0f}s",
             "validation OK" if not problems else "validation problems:\n" + "\n".join(problems))
    return 0


def _summarize_update(node: str, update: dict) -> tuple[str, str]:
    if node == "sentinel":
        anomalies = update.get("anomalies", [])
        by_cat = Counter(CATEGORIES[category_of(a)] for a in anomalies)
        detail = ", ".join(f"{k}: {v}" for k, v in by_cat.most_common()) or "no anomalies in this window"
        return f"Scanned metrics and logs → {len(anomalies)} anomalies", detail
    if node == "skeptic":
        v = Counter(t.verdict.value for t in update.get("trials", []))
        return (f"Put {sum(v.values())} anomalies on trial",
                f"CONFIRMED {v.get('CONFIRMED', 0)} · NEEDS_MORE_EVIDENCE {v.get('NEEDS_MORE_EVIDENCE', 0)} · DISMISSED {v.get('DISMISSED', 0)}")
    if node == "advisor_route":
        d: RouteDecision = update["route_log"][-1]
        return f"Route → {d.next_node}", d.reason
    if node == "oracle":
        inc, preds = update.get("incidents", []), update.get("predictions", [])
        if not inc and not preds:
            return "Correlation / prediction", "no incidents or forecasts (Oracle not merged yet, or nothing to correlate)"
        top = max(preds, key=lambda p: p.risk_score) if preds else None
        return (f"Correlated {len(inc)} incident(s), forecast {len(preds)} component(s)",
                f"highest risk: {top.component} {top.risk_score:.0%} ({RiskLevel(top.risk_level).value}), "
                f"failure in {ttf_text(top.ttf_lower_minutes, top.ttf_upper_minutes)}" if top else "no forecasts")
    if node == "advisor_recommend":
        recs = update.get("recommendations", [])
        return ("Recommendations", f"{len(recs)} action(s), {sum(r.blocked for r in recs)} blocked for low confidence"
                if recs else "no actions (Advisor not merged yet, or nothing at risk)")
    return node, ""


def cmd_analyze(args) -> int:
    render_banner()
    import os
    if args.no_llm:
        os.environ["LOGPULSE_LLM_MODE"] = "off"
    if not require_build(args.dataset, args.source):
        return 2
    from logpulse.agents.sentinel.early_warning import find_early_warnings
    from logpulse.graph.builder import build_monitoring_graph
    from logpulse.graph.state import initial_state

    split = load_json(processed_path(args.dataset, args.source, "split.json"))
    end = parse_time(args.end) or datetime.fromisoformat(split["end"])
    train_end = datetime.fromisoformat(split["train_end"])
    if args.start:
        start = parse_time(args.start)
    elif args.hours and args.hours > 0:
        start = max(train_end, end - timedelta(hours=args.hours))
    else:
        start = train_end
    llm_mode = os.environ.get("LOGPULSE_LLM_MODE", config.LLM_MODE)

    console.print(Panel(
        f"[bold]Dataset:[/bold] [{TEAL}]{args.dataset}[/{TEAL}] / {args.source}\n"
        f"[bold]Scan window:[/bold] {fmt_ts(start)} → {fmt_ts(end)} UTC  [dim](test period starts {fmt_ts(train_end)})[/dim]\n"
        f"[bold]LLM:[/bold] {llm_mode}",
        title=f"[bold {TEAL}]Log analysis run[/bold {TEAL}]", border_style=TEAL))

    t0 = time.perf_counter()
    state = dict(initial_state(args.dataset, args.source, start, end))
    graph = build_monitoring_graph()
    with console.status(f"[{TEAL}]agents working…") as status:
        for chunk in graph.stream(state, stream_mode="updates"):
            for node, update in chunk.items():
                update = update or {}
                for key, value in update.items():
                    state[key] = state.get(key, []) + value if key in ("route_log", "errors") else value
                title, detail = _summarize_update(node, update)
                status.stop()
                step(node, title, detail)
                for err in update.get("errors", []):
                    step("warn", "Agent error", err)
                status.start()

        status.update(f"[{GREEN}]mining early-warning signals…")
        warnings = find_early_warnings(args.dataset, args.source, min_support=args.min_support)
    if warnings:
        step("warnings", f"Found {len(warnings)} early-warning signals",
             f"signals in the train period that preceded incidents (min support {args.min_support})")
    else:
        step("warnings", "No early-warning signals",
             "no incidents in the train period to learn from" if args.dataset == "openstack" else
             f"no signal preceded ≥{args.min_support} train incidents")

    anomalies: list[Anomaly] = state.get("anomalies", [])
    load_window_errors(args.dataset, args.source, anomalies)
    trial_list: list[TrialResult] = state.get("trials", [])
    trials = {t.anomaly_id: t for t in trial_list}
    save_outputs = optional("logpulse.graph.run", "save_outputs")
    if save_outputs is not None:            # Day 2: Person 4's single writer (+ health.json)
        save_outputs(args.dataset, args.source, state)
        save_models(output_path(args.dataset, args.source, "early_warnings.json"), warnings)
    else:
        for name, models in (("anomalies.json", anomalies), ("trials.json", trial_list),
                             ("route_log.json", state.get("route_log", [])), ("early_warnings.json", warnings)):
            save_models(output_path(args.dataset, args.source, name), models)
    elapsed = time.perf_counter() - t0

    # ---------------- results
    verdicts = Counter(t.verdict for t in trial_list)
    summary = Text()
    summary.append("Anomalies detected: ", style="bold"); summary.append(f"{len(anomalies)}\n", style=TEAL)
    summary.append("Skeptic verdicts: ", style="bold")
    for v in (Verdict.CONFIRMED, Verdict.NEEDS_MORE_EVIDENCE, Verdict.DISMISSED):
        summary.append(f"{v.value} {verdicts.get(v, 0)}   ", style=VERDICT_STYLE[v])
    removed = verdicts.get(Verdict.DISMISSED, 0)
    summary.append(f"\nFalse alarms removed before reaching a human: ", style="bold")
    summary.append(f"{removed} ({removed / max(1, len(anomalies)):.0%})\n", style=GREEN)
    summary.append("Early-warning signals: ", style="bold"); summary.append(f"{len(warnings)}\n", style=GREEN)
    summary.append("Route: ", style="bold")
    summary.append(" → ".join(["sentinel", "skeptic"] + [d.next_node for d in state.get("route_log", [])]) + "\n", style=PURPLE)
    summary.append("Duration: ", style="bold"); summary.append(f"{elapsed:.1f} s", style="white")
    console.print()
    console.print(Panel(summary, title="[bold]Log Analysis Overview[/bold]", border_style=TEAL))

    cat = Table(title="Unusual patterns & error spikes", header_style=f"bold {BLUE}")
    cat.add_column("Category", style=AMBER); cat.add_column("Anomalies", justify="right")
    cat.add_column("Confirmed", justify="right", style=RED); cat.add_column("Dismissed", justify="right", style=GREEN)
    cat.add_column("Top components", style=GREEN)
    for key, label in CATEGORIES.items():
        group = [a for a in anomalies if category_of(a) == key]
        if not group:
            continue
        conf = sum(1 for a in group if trials.get(a.anomaly_id) and trials[a.anomaly_id].verdict == Verdict.CONFIRMED)
        dis = sum(1 for a in group if trials.get(a.anomaly_id) and trials[a.anomaly_id].verdict == Verdict.DISMISSED)
        comps = ", ".join(c for c, _ in Counter(a.component for a in group).most_common(4))
        cat.add_row(label, str(len(group)), str(conf), str(dis), comps)
    console.print(cat)

    ranked = sorted(anomalies, key=lambda a: (
        trials.get(a.anomaly_id).verdict != Verdict.CONFIRMED if trials.get(a.anomaly_id) else True,
        -SEVERITY_RANK[a.severity], -a.score))
    if ranked:
        console.print(anomalies_table(ranked[: args.top], trials, f"Top {min(args.top, len(ranked))} anomalies (confirmed first)"))
        console.print(f"\n[bold]🔎 Evidence for the top {min(args.cards, len(ranked))} anomalies[/bold]")
        for a in ranked[: args.cards]:
            anomaly_card(a, trials.get(a.anomaly_id))

    if warnings:
        console.print(warnings_table(warnings[: args.top]))
        console.print(f"\n[bold]⏱  Strongest early-warning signals, with evidence[/bold]")
        for i, w in enumerate(warnings[: min(3, args.cards)], 1):
            warning_card(w, i)

    if state.get("incidents"):
        console.print(incidents_table(state["incidents"][: args.top]))
    if state.get("predictions"):
        console.print(predictions_table(state["predictions"][: args.top]))
    for r in state.get("recommendations", [])[:2]:
        recommendation_card(r, r.target_id)

    console.print(f"[dim]Saved to {output_path(args.dataset, args.source, '')}[/dim]")
    console.print(f"[dim]Next: python -m logpulse show <anomaly_id> --dataset {args.dataset} --source {args.source}[/dim]")
    return 0


def cmd_anomalies(args) -> int:
    render_banner()
    anomalies, trials, _ = load_artifacts(args.dataset, args.source)
    load_window_errors(args.dataset, args.source, anomalies)
    if not anomalies:
        error(f"no anomalies.json yet. Run: python -m logpulse analyze --dataset {args.dataset} --source {args.source}")
        return 2
    sel = [a for a in anomalies
           if (not args.category or category_of(a) == args.category)
           and (not args.component or a.component == args.component)
           and (not args.severity or a.severity.value == args.severity.upper())
           and (not args.verdict or (trials.get(a.anomaly_id) and trials[a.anomaly_id].verdict.value == args.verdict.upper()))]
    sel.sort(key=lambda a: (-SEVERITY_RANK[a.severity], -a.score))
    console.print(anomalies_table(sel[: args.limit], trials, f"{len(sel)} anomalies (showing {min(len(sel), args.limit)})"))
    for a in sel[: args.limit]:
        console.print(f"  [dim]{a.anomaly_id}[/dim]")
    return 0


def cmd_show(args) -> int:
    render_banner()
    anomalies, trials, _ = load_artifacts(args.dataset, args.source)
    match = [a for a in anomalies if a.anomaly_id == args.anomaly_id]
    if not match:
        error(f"anomaly {args.anomaly_id!r} not found in {output_path(args.dataset, args.source, 'anomalies.json')}")
        return 2
    load_window_errors(args.dataset, args.source, match)
    anomaly_card(match[0], trials.get(args.anomaly_id))
    return 0


def cmd_warnings(args) -> int:
    render_banner()
    path = output_path(args.dataset, args.source, "early_warnings.json")
    if args.refresh or not path.exists():
        if not require_build(args.dataset, args.source):
            return 2
        from logpulse.agents.sentinel.early_warning import find_early_warnings
        with console.status(f"[{GREEN}]mining early-warning signals…"):
            save_models(path, find_early_warnings(args.dataset, args.source, min_support=args.min_support))
    warnings = load_models(path, EarlyWarning)
    if not warnings:
        step("warnings", "No early-warning signals", "nothing in the train period preceded enough incidents")
        return 0
    console.print(warnings_table(warnings[: args.limit]))
    for i, w in enumerate(warnings[: args.cards], 1):
        warning_card(w, i)
    return 0


def cmd_trace(args) -> int:
    render_banner()
    if not require_build(args.dataset, args.source):
        return 2
    from logpulse.agents.oracle.correlation import trace_requests
    from logpulse.data import store
    events = store.load_events(args.dataset, args.source)
    if args.request:
        ids, column = args.request, "request_id"
    elif args.instance:
        ids, column = args.instance, "instance_id"
    else:
        inc = store.load_incidents(args.dataset, args.source)
        ids = [i.split(":", 2)[2] for i in inc["incident_id"] if i.startswith("gt:openstack:")]
        column = "instance_id"
        if not ids:
            error("no labelled failed instances here; pass --instance or --request")
            return 2
        step("oracle", f"Tracing {len(ids)} failed VM instance(s)", ", ".join(i[:8] for i in ids))
    edges = trace_requests(events, ids, id_column=column)
    if not edges:
        step("warn", "No cross-service hops found", f"ids not seen in two services ({column})")
        return 0
    t = Table(title=f"Request trace across services ({column})", header_style=f"bold {BLUE}")
    t.add_column("From", style=GREEN); t.add_column("→ To", style=GREEN)
    t.add_column("Median lag", justify="right"); t.add_column("Share of traces", justify="right"); t.add_column("Method", style="grey62")
    for e in edges:
        t.add_row(e.source, e.target, f"{e.lag_seconds:.2f} s", f"{e.strength:.0%}", e.method)
    console.print(t)
    return 0


def cmd_timeline(args) -> int:
    render_banner()
    if not require_build(args.dataset, args.source):
        return 2
    from logpulse.agents.oracle.timeline import build_timeline
    from logpulse.data import store
    anomalies, trials, _ = load_artifacts(args.dataset, args.source)
    if args.anomaly:
        target = next((a for a in anomalies if a.anomaly_id == args.anomaly), None)
        if target is None:
            error(f"anomaly {args.anomaly!r} not found")
            return 2
        component = target.component
        start, end = target.window_start - timedelta(minutes=args.pad), target.window_end + timedelta(minutes=args.pad)
    else:
        if not (args.component and args.start and args.end):
            error("give --anomaly <id>, or --component with --start and --end")
            return 2
        component, start, end = args.component, parse_time(args.start), parse_time(args.end)
    chosen = [a for a in anomalies if a.component == component and a.window_end > start and a.window_start < end
              and (not trials.get(a.anomaly_id) or trials[a.anomaly_id].verdict != Verdict.DISMISSED)]
    events = store.load_events(args.dataset, args.source, start=start, end=end, components=[component])
    timeline = build_timeline(chosen, events, max_log_items=args.max_logs)
    t = Table(title=f"Timeline · {component} · {fmt_ts(start)} → {fmt_ts(end)}", header_style=f"bold {BLUE}", expand=True)
    t.add_column("Time (UTC)", style=TEAL, no_wrap=True); t.add_column("Kind", no_wrap=True); t.add_column("Ref", style="grey50")
    t.add_column("What happened", style="white", overflow="fold")
    kind_style = {"anomaly": RED, "log": "grey70", "prediction": AMBER, "incident": f"bold {RED}"}
    for ev in timeline:
        t.add_row(fmt_ts(ev.timestamp), Text(ev.kind, style=kind_style.get(ev.kind, "white")), ev.ref_id, ev.label)
    console.print(t)
    return 0


def cmd_ask(args) -> int:
    render_banner()
    if args.no_llm:
        import os
        os.environ["LOGPULSE_LLM_MODE"] = "off"
    answer_question = optional("logpulse.agents.advisor.qa", "answer_question")
    if answer_question is not None:
        from logpulse.llm.client import llm_agent
        with llm_agent("advisor"), console.status(f"[{TEAL}]Advisor consulting the agents…"):
            ans = answer_question(args.question, args.dataset, args.source)
        step("advisor_route", "Consulted " + ", ".join(a.value for a in ans.agents_consulted),
             f"{len(ans.cited_event_ids)} log lines cited"
             + (f" · {ans.unsupported_claims_removed} uncited claim(s) removed" if ans.unsupported_claims_removed else ""))
        console.print(Panel(Text(ans.answer, style="white"), title=f"[bold]{args.question}[/bold]", border_style=TEAL))
        for r in ans.recommendations[:2]:
            recommendation_card(r, r.target_id)
        return 0

    from logpulse.agents.advisor.router import route_question
    from logpulse.contracts import AgentName
    from logpulse.llm.client import llm_agent
    with llm_agent("advisor"), console.status(f"[{TEAL}]Advisor routing the question…"):
        route = route_question(args.question)
    step("advisor_route", "Question routed to " + ", ".join(a.value for a in route.agents), route.reason)
    anomalies, trials, warnings = load_artifacts(args.dataset, args.source)
    words = {w.upper() for w in re.findall(r"[A-Za-z0-9_-]+", args.question)} | {w.upper() for w in re.findall(r"[A-Za-z0-9_]+", args.question)}
    focus = [a for a in anomalies if a.component.upper() in words] or anomalies
    load_window_errors(args.dataset, args.source, focus)
    if AgentName.SENTINEL in route.agents and focus:
        focus = sorted(focus, key=lambda a: (-SEVERITY_RANK[a.severity], -a.score))
        console.print(anomalies_table(focus[:5], trials, "Sentinel: most relevant anomalies"))
        anomaly_card(focus[0], trials.get(focus[0].anomaly_id))
    if AgentName.SKEPTIC in route.agents and trials:
        v = Counter(t.verdict.value for t in trials.values())
        step("skeptic", "Skeptic verdicts", ", ".join(f"{k} {n}" for k, n in v.most_common()))
    if AgentName.ORACLE in route.agents:
        if warnings:
            console.print(warnings_table(warnings[:5]))
        step("oracle", "Oracle root cause / prediction", "full Oracle answers arrive with Day 2 (correlation graph + prediction)")
    if not anomalies:
        error(f"no analysis yet. Run: python -m logpulse analyze --dataset {args.dataset} --source {args.source}")
    return 0


# --------------------------------------------------------------------------- Day 2 commands

def cmd_incidents(args) -> int:
    render_banner()
    incidents = load_models(output_path(args.dataset, args.source, "incidents.json"), CorrelatedIncident)
    if not incidents:
        return waiting("incidents.json", "the Oracle (Person 3)", args.dataset, args.source)
    if args.id:
        incidents = [i for i in incidents if i.incident_id == args.id]
        if not incidents:
            error(f"incident {args.id!r} not found")
            return 2
    if args.component:
        incidents = [i for i in incidents if args.component in i.components]
    console.print(incidents_table(incidents[: args.limit]))
    for n, inc in enumerate(incidents[: args.cards], 1):
        incident_card(inc, n)
    return 0


def cmd_predict(args) -> int:
    render_banner()
    preds = load_models(output_path(args.dataset, args.source, "predictions.json"), Prediction)
    health_path = output_path(args.dataset, args.source, "health.json")
    health = load_json(health_path) if health_path.exists() else []
    if args.component:
        preds = [p for p in preds if p.component == args.component]
        health = [h for h in health if h.get("component") == args.component]
    if not preds and not health:
        return waiting("predictions.json / health.json", "the Oracle's prediction step (Person 2)", args.dataset, args.source)
    if health:
        console.print(health_table(health[: args.limit]))
    if preds:
        console.print(predictions_table(preds[: args.limit]))
        top = sorted(preds, key=lambda p: -p.risk_score)[: args.cards]
        for p in top:
            if p.evidence:
                console.print(Padding(evidence_table(p.evidence[:5], f"Why {p.component}: evidence"), (0, 0, 1, 3)))
    else:
        step("oracle", "Forecast clear", "no component has a forecast in this window")
    return 0


def cmd_recommend(args) -> int:
    render_banner()
    recs = load_models(output_path(args.dataset, args.source, "recommendations.json"), Recommendation)
    if not recs:
        return waiting("recommendations.json", "the Advisor (Person 4)", args.dataset, args.source)
    preds = {p.prediction_id: p for p in load_models(output_path(args.dataset, args.source, "predictions.json"), Prediction)}
    for r in recs[: args.limit]:
        p = preds.get(r.target_id)
        recommendation_card(r, f"{p.component} (risk {p.risk_score:.0%})" if p else r.target_id)
    blocked = sum(r.blocked for r in recs)
    console.print(f"[dim]{len(recs)} recommendations · {blocked} blocked for low confidence · every action needs approval[/dim]")
    return 0


def cmd_replay(args) -> int:
    render_banner()
    if not require_build(args.dataset, args.source):
        return 2
    from logpulse.data.day2_contracts import DemoScenario
    from logpulse.data.replay import run_replay, select_demo_incident
    scen_path = output_path(args.dataset, args.source, "demo_scenario.json")
    if args.incident_id is None and (args.reselect or not scen_path.exists()):
        with console.status(f"[{TEAL}]choosing the demo incident…"):
            select_demo_incident(args.dataset, args.source, args.minutes_before)
    if args.incident_id is None:
        scen = DemoScenario.model_validate(load_json(scen_path))
        console.print(Panel(
            f"[bold]Incident:[/bold] [{TEAL}]{scen.incident_id}[/{TEAL}] on [bold]{scen.component}[/bold], "
            f"started {fmt_ts(scen.incident_start)} UTC\n[grey62]{scen.reason}[/grey62]",
            title=f"[bold {TEAL}]Time-travel replay[/bold {TEAL}]", border_style=TEAL))
    from logpulse.data.day2_contracts import REPLAY_STEP
    console.print(f"[dim]Agents re-run every {args.step or REPLAY_STEP[args.dataset]} as if live; LLM "
                  f"{'on' if args.use_llm else 'off'}. Writes replay.json only.[/dim]")

    def show(frame) -> None:
        level = RiskLevel(frame.risk_level)
        style = f"bold {RED}" if frame.incident_started else RISK_STYLE[level]
        line = Text()
        line.append("● ", style=style)
        line.append(f"{fmt_ts(frame.as_of)[11:16]}  ", style="grey50")
        line.append(frame.headline, style="bold white" if frame.incident_started or level != RiskLevel.LOW else "grey74")
        if frame.confirmed_ids or frame.dismissed_ids:
            line.append(f"   ({len(frame.confirmed_ids)} confirmed, {len(frame.dismissed_ids)} dismissed)", style="grey50")
        console.print(line)

    frames = run_replay(args.dataset, args.source, args.incident_id, minutes_before=args.minutes_before,
                        minutes_after=args.minutes_after, step=args.step, use_llm=args.use_llm, on_frame=show)
    first = next((f for f in frames if f.incident_started), None)
    lead = None
    if first and "predicted" in first.headline:
        lead = first.headline.split("predicted ")[1]
    console.print(Panel(
        (f"[bold {GREEN}]Predicted {lead}[/bold {GREEN}] before the first alert line." if lead else
         f"[{AMBER}]No forecast before the incident started.[/{AMBER}] "
         "[grey62](Needs the Oracle's prediction step and a demo incident with a visible precursor.)[/grey62]"),
        title="[bold]Result[/bold]", border_style=GREEN if lead else AMBER))
    console.print(f"[dim]Saved {output_path(args.dataset, args.source, 'replay.json')}[/dim]")
    return 0


def cmd_scorecard(args) -> int:
    render_banner()
    if not require_build(args.dataset, args.source):
        return 2
    from logpulse.data.evaluate import build_scorecard
    with console.status(f"[{TEAL}]scoring against test-period incidents…"):
        s = build_scorecard(args.dataset, args.source)

    def pct(x):
        return "-" if x is None else f"{x:.0%}"

    def mins(x):
        return "-" if x is None else f"{x:.0f} min"

    def better(ours, base, higher=True):
        if ours is None or base is None:
            return Text("")
        win = ours > base if higher else ours < base
        return Text("better" if win else "worse", style=GREEN if win else RED)

    t = Table(title=f"Scorecard · {args.dataset}/{args.source} · {s.incidents_in_test} test-period incidents",
              header_style=f"bold {BLUE}")
    t.add_column("Metric"); t.add_column("LogPulse", justify="right", style="bold")
    t.add_column("Existing method", justify="right", style="grey70"); t.add_column("")
    t.add_row("Median lead time", mins(s.median_lead_minutes), mins(s.baseline_median_lead_minutes),
              better(s.median_lead_minutes, s.baseline_median_lead_minutes))
    t.add_row("Failures warned before they started", pct(s.warned_share), pct(s.baseline_warned_share),
              better(s.warned_share, s.baseline_warned_share))
    t.add_row("Forecast precision", pct(s.precision), "-", Text(""))
    t.add_row("Forecast recall", pct(s.recall), "-", Text(""))
    t.add_row("Forecasts scored", str(s.predictions), "-", Text(""))
    t.add_row("False alarms: Sentinel → after Skeptic", f"{s.false_alarms_sentinel_only} → {s.false_alarms_after_skeptic}",
              "-", Text(f"{s.false_alarm_reduction:.0%} fewer", style=GREEN))
    t.add_row("Real alerts the Skeptic dismissed", str(s.real_alerts_dismissed), "-",
              Text("check" if s.real_alerts_dismissed else "", style=AMBER))
    t.add_row("Forecast range coverage (target 90%)", pct(s.interval_coverage), "-", Text(""))
    if s.chaos_injected:
        t.add_row("Chaos test caught", f"{s.chaos_caught}/{s.chaos_injected}", "-", Text(""))
    console.print(t)
    for n in s.notes:
        console.print(f"  [dim]•[/dim] [grey62]{n}[/grey62]")
    console.print(f"[dim]Saved {output_path(args.dataset, args.source, 'scorecard.json')}[/dim]")
    return 0


def cmd_report(args) -> int:
    render_banner()
    path = output_path(args.dataset, args.source, "report.md")
    write_report = optional("logpulse.agents.advisor.report", "write_report")
    if write_report is not None:
        with console.status(f"[{TEAL}]writing the report…"):
            path = write_report(args.dataset, args.source)
    elif not path.exists():
        return waiting("report.md", "the Advisor's report writer (Person 4)", args.dataset, args.source, then="report")
    else:
        step("warn", "Report writer not merged yet", "showing the last report.md on disk")
    step("advisor_recommend", "Report ready", str(path))
    if args.open:
        if sys.platform == "win32":
            os.startfile(path)  # type: ignore[attr-defined]
        else:
            subprocess.call(["open" if sys.platform == "darwin" else "xdg-open", str(path)])
    return 0


def cmd_profile(args) -> int:
    render_banner()
    path = output_path(args.dataset, args.source, "profile.json")
    if not path.exists():
        error(f"{path} missing. Run: python -m logpulse build --dataset {args.dataset} --source {args.source}")
        return 2
    p = load_json(path)
    body = (f"[bold]Events:[/bold] {p['n_events']:,}   [bold]Span:[/bold] {p['days']} days   "
            f"[bold]Components:[/bold] {len(p['components'])}   [bold]Alert share:[/bold] {p['alert_share']:.2%}\n"
            f"[bold]Range:[/bold] {p['start'][:19]} → {p['end'][:19]} UTC\n"
            f"[bold]Levels:[/bold] " + ", ".join(f"{k} {v:,}" for k, v in p["levels"].items()) + "\n"
            f"[bold]Incidents:[/bold] {p['incidents']['total']:,} (train {p['incidents']['train']:,} / test {p['incidents']['test']:,})")
    console.print(Panel(body, title=f"[bold]{args.dataset}/{args.source} profile[/bold]", border_style=TEAL))
    t = Table(title="Top templates", header_style=f"bold {BLUE}", expand=True)
    t.add_column("Template", style=TEAL, no_wrap=True); t.add_column("Count", justify="right"); t.add_column("Level"); t.add_column("Text", overflow="fold")
    for r in p["top_templates"][:10]:
        t.add_row(r["template_id"], f"{r['count']:,}", r["dominant_level"], r["template"])
    console.print(t)
    for note in p["notes"]:
        console.print(f"  [dim]•[/dim] {note}")
    return 0


def cmd_baselines(args) -> int:
    render_banner()
    path = config.OUTPUT_DIR / "baselines.json"
    if not path.exists():
        with console.status(f"[{TEAL}]computing baselines on full data…"):
            from logpulse.data.baselines import run_baselines
            run_baselines("full")
    b = load_json(path)["bgl"]
    t = Table(title="Existing methods on BGL (full) — the bar LogPulse must beat", header_style=f"bold {BLUE}")
    t.add_column("Method"); t.add_column("F1", justify="right"); t.add_column("Precision", justify="right"); t.add_column("Recall", justify="right")
    rows = [("New events, AIT protocol (random 1% train)", b["new_events_per_event"]["random_1pct_ait_protocol"]),
            ("New events, realistic time split", b["new_events_per_event"]["chronological"]),
            ("Count-vector clustering (best threshold)", b["count_vector_clustering"]),
            ("Count-vector clustering + idf", b["count_vector_clustering_idf"])]
    for name, r in rows:
        t.add_row(name, f"{r['f1']:.3f}", f"{r['precision']:.3f}", f"{r['recall']:.3f}")
    console.print(t)
    lt = b["new_event_lead_time"]
    console.print(f"[bold]Lead time:[/bold] existing methods warned before [bold]{lt['warned_share']:.0%}[/bold] of test incidents "
                  f"(median {lt['median_lead_min']} min) with {lt['flagged_non_alert_lines']:,} flagged normal lines.")
    return 0


def cmd_api(args) -> int:
    render_banner()
    import uvicorn
    console.print(f"[{TEAL}]API on http://{args.host}:{args.port}/api/health[/{TEAL}]  (Ctrl+C to stop)")
    uvicorn.run("logpulse.api.server:app", host=args.host, port=args.port)
    return 0


def cmd_dashboard(args) -> int:
    """Start the React dashboard (web/, Vite dev server) and, unless --no-api, the FastAPI server for Live mode."""
    render_banner()
    web = config.ROOT_DIR / "web"
    npm = shutil.which("npm.cmd" if sys.platform == "win32" else "npm")
    if npm is None:
        error("Node.js (npm) not found. Install Node.js 22, then re-run.")
        return 2
    if not (web / "node_modules").exists():
        step("data", "Installing web dependencies", f"npm install in {web} (first run only)")
        if subprocess.call([npm, "install"], cwd=web) != 0:
            error("npm install failed")
            return 2
    api = None
    if not args.no_api:
        api = subprocess.Popen([sys.executable, "-m", "uvicorn", "logpulse.api.server:app", "--port", str(args.api_port)],
                               cwd=config.ROOT_DIR)
        step("data", f"API on http://127.0.0.1:{args.api_port}", "Live mode in the dashboard reads from here")
    step("data", f"Dashboard on http://localhost:{args.port}", "switch Live API / Demo data in the top bar (Ctrl+C to stop)")
    env = {**os.environ, "LOGPULSE_API_URL": f"http://127.0.0.1:{args.api_port}"}
    try:
        return subprocess.call([npm, "run", "dev", "--", "--port", str(args.port)], cwd=web, env=env)
    finally:
        if api is not None:
            api.terminate()


# --------------------------------------------------------------------------- argparse

def _ds(p, default="bgl", allow_all=False):
    p.add_argument("--dataset", choices=[*DATASETS, "all"] if allow_all else DATASETS, default=default)
    p.add_argument("--source", choices=SOURCES, default=DEFAULT_SOURCE)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="logpulse", description="LogPulse — Predictive Incident Intelligence")
    sub = parser.add_subparsers(dest="command", help="Available subcommands")

    sub.add_parser("status", help="Data, agents and Gemini key status")
    p = sub.add_parser("build", help="Build processed data (parse, templates, metrics, incidents, split)")
    _ds(p, default="all", allow_all=True)

    p = sub.add_parser("analyze", help="Run the log-analysis agents: anomalies, error spikes, early warnings")
    _ds(p)
    p.add_argument("--start", help="ISO start (UTC); default: last --hours of the test period")
    p.add_argument("--end", help="ISO end (UTC); default: end of data")
    p.add_argument("--hours", type=float, default=24, help="window length when --start is not given (0 = whole test period)")
    p.add_argument("--no-llm", action="store_true", help="deterministic text only (LOGPULSE_LLM_MODE=off)")
    p.add_argument("--min-support", type=int, default=3, help="early warnings: minimum incidents preceded")
    p.add_argument("--top", type=int, default=10, help="rows in tables")
    p.add_argument("--cards", type=int, default=3, help="detailed evidence cards")

    p = sub.add_parser("anomalies", help="List saved anomalies with filters")
    _ds(p)
    p.add_argument("--category", choices=list(CATEGORIES))
    p.add_argument("--component"); p.add_argument("--severity", choices=[s.value.lower() for s in Severity])
    p.add_argument("--verdict", choices=[v.value.lower() for v in Verdict]); p.add_argument("--limit", type=int, default=20)

    p = sub.add_parser("show", help="One anomaly with its Skeptic trial and evidence")
    p.add_argument("anomaly_id"); _ds(p)

    p = sub.add_parser("warnings", help="Early-warning signals with evidence")
    _ds(p)
    p.add_argument("--refresh", action="store_true"); p.add_argument("--min-support", type=int, default=3)
    p.add_argument("--limit", type=int, default=10); p.add_argument("--cards", type=int, default=3)

    p = sub.add_parser("trace", help="Oracle: trace requests/instances across OpenStack services")
    _ds(p, default="openstack")
    p.add_argument("--instance", nargs="+"); p.add_argument("--request", nargs="+")

    p = sub.add_parser("timeline", help="Oracle: chronological timeline of anomalies and log lines")
    _ds(p)
    p.add_argument("--anomaly"); p.add_argument("--component"); p.add_argument("--start"); p.add_argument("--end")
    p.add_argument("--pad", type=int, default=30, help="minutes around --anomaly"); p.add_argument("--max-logs", type=int, default=20)

    p = sub.add_parser("ask", help="Ask the Advisor a question about the analysis")
    p.add_argument("question"); _ds(p)
    p.add_argument("--no-llm", action="store_true", help="keyword routing only (LOGPULSE_LLM_MODE=off)")

    p = sub.add_parser("incidents", help="Oracle: correlated incidents, root cause and how it spread")
    _ds(p); p.add_argument("--id"); p.add_argument("--component")
    p.add_argument("--limit", type=int, default=10); p.add_argument("--cards", type=int, default=2)

    p = sub.add_parser("predict", help="Oracle: failure risk, time-to-failure ranges and service health")
    _ds(p); p.add_argument("--component")
    p.add_argument("--limit", type=int, default=15); p.add_argument("--cards", type=int, default=1)

    p = sub.add_parser("recommend", help="Advisor: recommended actions with evidence")
    _ds(p); p.add_argument("--limit", type=int, default=5)

    p = sub.add_parser("replay", help="Time-travel replay: re-run the agents step by step before an incident")
    _ds(p); p.add_argument("--incident-id", help="replay this ground-truth incident (default: demo scenario)")
    p.add_argument("--reselect", action="store_true", help="choose the demo incident again first")
    p.add_argument("--minutes-before", type=int, default=60); p.add_argument("--minutes-after", type=int, default=10)
    p.add_argument("--step", help="e.g. 5min (default: 5min BGL, 1min OpenStack)")
    p.add_argument("--use-llm", action="store_true", help="let agents call Gemini during replay")

    p = sub.add_parser("scorecard", help="Evaluate on the test period vs the existing-method baseline")
    _ds(p)

    p = sub.add_parser("report", help="Write the markdown report (Advisor) and print its path")
    _ds(p); p.add_argument("--open", action="store_true", help="open report.md afterwards")

    p = sub.add_parser("profile", help="Dataset profile"); _ds(p)
    sub.add_parser("baselines", help="Existing-method baseline numbers")
    p = sub.add_parser("api", help="Start the FastAPI server")
    p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8000)
    p = sub.add_parser("dashboard", help="Start the web dashboard (and the API for Live mode)")
    p.add_argument("--port", type=int, default=5173); p.add_argument("--api-port", type=int, default=8000)
    p.add_argument("--no-api", action="store_true", help="do not start the API (Demo data only, or API already running)")
    return parser


COMMANDS = {
    "status": cmd_status, "build": cmd_build, "analyze": cmd_analyze, "anomalies": cmd_anomalies,
    "show": cmd_show, "warnings": cmd_warnings, "trace": cmd_trace, "timeline": cmd_timeline,
    "ask": cmd_ask, "incidents": cmd_incidents, "predict": cmd_predict, "recommend": cmd_recommend,
    "replay": cmd_replay, "scorecard": cmd_scorecard, "report": cmd_report, "profile": cmd_profile, "baselines": cmd_baselines, "api": cmd_api, "dashboard": cmd_dashboard,
}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        render_banner()
        parser.print_help()
        return 0
    try:
        return COMMANDS[args.command](args) or 0
    except (FileNotFoundError, ValueError) as exc:
        error(str(exc))
        return 2
    except KeyboardInterrupt:
        console.print(f"[{AMBER}]Interrupted.[/{AMBER}]")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
