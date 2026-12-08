"""Build demo fixtures for the web UI (Person 1).

    python scripts/p1_make_demo_data.py [--source sample]

Writes web/public/demo/{source}/{dataset}/*.json (+ report.md).

* Day 1 files (anomalies, trials, early_warnings, route_log, profile) are copied unchanged:
  real pipeline output.
* Day 2 files (incidents, predictions, health, failure_patterns, evidence_graphs, recommendations,
  replay, scorecard, demo_scenario, answers, report.md) are ILLUSTRATIVE stand-ins built from those
  real anomalies and real event ids, so the UI can be designed and demoed before Persons 2-4 deliver.
  The UI labels them as demo data. Replace with live mode (FastAPI) once D4/D5/D6 land.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from logpulse.config import DATASETS, INCIDENT_GAP, LOOKBACK_MINUTES, OUTPUT_DIR, ROOT_DIR, output_path
from logpulse.contracts import Anomaly, EarlyWarning, RouteDecision, TrialResult
from logpulse.data import store
from logpulse.io import load_json, load_models
from logpulse.llm.redact import redact_evidence, redact_text

DEMO_DIR = ROOT_DIR / "web" / "public" / "demo"
SEV_W = {"CRITICAL": 1.0, "HIGH": 0.7, "MEDIUM": 0.4, "LOW": 0.2}
SEV_P = {"CRITICAL": 0.30, "HIGH": 0.20, "MEDIUM": 0.10, "LOW": 0.05}

PLAYBOOKS = {
    "bgl": [
        (("ddr", "ce sym", "parity", "corrected"), "Drain and replace the node card with rising correctable memory errors",
         ["Mark the affected node card as draining so the scheduler stops placing new jobs on it",
          "Check the correctable-error counters on each DIMM of the node card",
          "Schedule a hardware swap of the node card in the next maintenance window",
          "Re-run the jobs that were on the card on a healthy midplane"],
         "Prevents an uncorrectable memory failure and the job crashes that follow", 45, "MEDIUM"),
        (("tlb", "storage interrupt", "machine check", "fpr", "gpr", "lr:", "cr:", "xer"),
         "Isolate the failing compute nodes and move their jobs",
         ["Take the compute nodes that report kernel interrupts out of the job pool",
          "Collect the core dumps and register dumps for the vendor ticket",
          "Restart the affected jobs on another rack",
          "Watch the rack for repeat interrupts for 30 minutes before returning nodes"],
         "Stops repeated kernel faults from killing more jobs on this rack", 30, "HIGH"),
        (("ciod", "control stream", "message prefix", "socket"), "Restart the I/O daemon on the affected rack",
         ["Check the link between the I/O node and its compute nodes",
          "Restart the ciod I/O daemon on the rack's I/O nodes",
          "Confirm compute nodes reconnect and jobs resume reading input"],
         "Restores job I/O on the rack before jobs time out", 15, "MEDIUM"),
    ],
    "openstack": [
        (("took", "spawn", "seconds", "build"), "Move new VM builds off the slow compute host",
         ["Check CPU, disk and image-cache load on the compute host",
          "Disable the host in the scheduler until spawn times are normal again",
          "Clear stale images from the image cache"],
         "Keeps new VM requests within their normal build time", 20, "MEDIUM"),
        (("instance", "lifecycle", "terminat", "sync", "deleting"), "Inspect the failing VM's host and re-schedule the instance",
         ["Open the instance's event history on nova-compute",
          "Check the hypervisor log on its host for errors at the same time",
          "Re-schedule the instance to another host if it is stuck"],
         "Recovers the affected VM and protects other VMs on the host", 25, "MEDIUM"),
        (("status: 5", "error", "exception"), "Check nova-api workers and the database connection pool",
         ["Look at nova-api worker health and request latency",
          "Check the database connection pool for exhaustion",
          "Scale nova-api workers if requests are queueing"],
         "Brings API errors back to normal for users", 20, "HIGH"),
    ],
}
GENERIC = ("Investigate the component with the earliest anomaly",
           ["Review the cited log lines on the root component", "Check recent changes on that component",
            "Escalate to the owning team with this evidence"], "Shortens time to diagnosis", 30, "MEDIUM")


def iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def ts(s) -> datetime:
    return pd.Timestamp(s).tz_convert("UTC").to_pydatetime() if pd.Timestamp(s).tzinfo else \
        pd.Timestamp(s).tz_localize("UTC").to_pydatetime()


def ev_dump(refs) -> list[dict]:
    return [r.model_dump(mode="json") for r in redact_evidence(list(refs))]


_ID_KEY = re.compile(r"(^|_)ids?$")
_KEEP_KEYS = {"source", "target", "node_id"}       # component / node ids in graph edges


def redact_json(data, key: str = ""):
    """Redact IPs, tokens and request ids in every text value; id fields stay intact so citations still resolve."""
    if _ID_KEY.search(key) or key in _KEEP_KEYS:
        return data
    if isinstance(data, str):
        return redact_text(data)
    if isinstance(data, list):
        return [redact_json(x, key) for x in data]
    if isinstance(data, dict):
        return {k: redact_json(v, k) for k, v in data.items()}
    return data


def write(dir_: Path, name: str, data) -> None:
    data = json.loads(json.dumps(data, default=str))
    (dir_ / name).write_text(json.dumps(redact_json(data), indent=2), encoding="utf-8")


# ----------------------------------------------------------------------------------------------

def group_incidents(dataset: str, confirmed: list[Anomaly]) -> list[list[Anomaly]]:
    gap = timedelta(minutes=pd.Timedelta(INCIDENT_GAP[dataset]).total_seconds() / 60)
    groups: list[list[Anomaly]] = []
    end = None
    for a in sorted(confirmed, key=lambda a: a.window_start):
        if groups and a.window_start <= end + gap:
            groups[-1].append(a)
            end = max(end, a.window_end)
        else:
            groups.append([a])
            end = a.window_end
    return sorted(groups, key=lambda g: -sum(SEV_W[a.severity.value] for a in g))[:6]


def build_incidents(dataset: str, confirmed: list[Anomaly]) -> list[dict]:
    out = []
    for n, group in enumerate(group_incidents(dataset, confirmed)):
        start = min(a.window_start for a in group)
        end = max(a.window_end for a in group)
        first_seen: dict[str, datetime] = {}
        for a in sorted(group, key=lambda a: a.window_start):
            first_seen.setdefault(a.component, a.window_start)
        comps = list(first_seen)
        by_comp = defaultdict(list)
        for a in group:
            by_comp[a.component].append(a)
        span = max((first_seen[c] - start).total_seconds() for c in comps) or 1
        roots = []
        peak = max(a.score for a in group) or 1
        for c in comps:
            earliest = 1 - (first_seen[c] - start).total_seconds() / span if len(comps) > 1 else 1
            share = len(by_comp[c]) / len(group)
            sev = max(SEV_W[a.severity.value] for a in by_comp[c])
            strength = max(a.score for a in by_comp[c]) / peak
            score = round(0.35 * earliest + 0.25 * share + 0.15 * sev + 0.25 * strength, 3)
            top = max(by_comp[c], key=lambda a: a.score)
            tpl = (top.template_ids or [None])[0]
            later = [d for d in comps if first_seen[d] > first_seen[c]]
            expl = (f"{c} shows its first anomaly at {first_seen[c]:%H:%M}"
                    + (f", before {', '.join(later[:3])}" if later else "")
                    + f"; {len(by_comp[c])} of {len(group)} anomalies in this incident; strongest: {top.summary}.")
            roots.append({"component": c, "template_id": tpl, "score": score, "explanation": expl,
                          "evidence": ev_dump(top.evidence[:4])})
        roots.sort(key=lambda r: -r["score"])
        method = "request_trace" if dataset == "openstack" else "co_occurrence"
        edges = []
        for a, b in zip(comps, comps[1:]):
            edges.append({"source": a, "target": b, "lag_seconds": (first_seen[b] - first_seen[a]).total_seconds(),
                          "strength": round(min(1.0, 0.45 + 0.1 * len(by_comp[b])), 2), "method": method})
        timeline = []
        for a in sorted(group, key=lambda a: a.window_start)[:14]:
            timeline.append({"timestamp": iso(a.window_start), "component": a.component, "kind": "anomaly",
                             "ref_id": a.anomaly_id, "label": f"[{a.severity.value}] {a.summary}"})
            for e in redact_evidence(a.evidence[:1]):
                timeline.append({"timestamp": iso(e.timestamp), "component": e.component, "kind": "log",
                                 "ref_id": e.event_id, "label": f"{e.level} {e.snippet[:140]}"})
        timeline.sort(key=lambda t: t["timestamp"])
        out.append({"incident_id": f"inc:{dataset}:{start:%Y%m%dT%H%M}:{n}", "dataset": dataset,
                    "start": iso(start), "end": iso(end), "components": comps,
                    "anomaly_ids": [a.anomaly_id for a in group], "edges": edges,
                    "root_causes": roots[:3], "timeline": timeline})
    return out


def build_patterns(dataset: str, source: str, confirmed: list[Anomaly], warnings: list[EarlyWarning]) -> list[dict]:
    templates = store.load_templates(dataset, source).set_index("template_id")["template"].astype(str)
    counts = Counter(t for a in confirmed for t in a.template_ids)
    warn_t = [w.template_id for w in warnings if w.template_id]
    pool = list(dict.fromkeys(warn_t + [t for t, _ in counts.most_common(30)]))
    comps = [c for c, _ in Counter(a.component for a in confirmed).most_common(4)]
    out = []
    for i in range(min(5, max(0, len(pool) - 2))):
        steps = pool[i:i + 3 + (i % 3)][:5]
        if len(steps) < 2:
            break
        ex = [e for a in confirmed for e in a.evidence if e.template_id in steps][:4]
        out.append({"pattern_id": f"{dataset}:fp:{i + 1:03d}", "dataset": dataset, "steps": steps,
                    "step_labels": [templates.get(s, s)[:80] for s in steps], "support": 9 - i,
                    "failure_rate": round(0.86 - 0.09 * i, 2), "median_lead_minutes": [24, 18, 31, 12, 40][i],
                    "components": comps[:2 + i % 2], "examples": ev_dump(ex)})
    return out


def build_predictions(dataset: str, as_of: datetime, confirmed: list[Anomaly], patterns: list[dict],
                      incidents: list[dict]) -> list[dict]:
    by_comp = defaultdict(list)
    for a in confirmed:
        by_comp[a.component].append(a)
    preds = []
    for rank, (comp, items) in enumerate(sorted(by_comp.items(), key=lambda kv: -sum(SEV_P[a.severity.value] for a in kv[1]))[:6]):
        p_anom = min(0.6, sum(SEV_P[a.severity.value] for a in items))
        pat = patterns[rank % len(patterns)] if patterns else None
        matched = max(1, len(pat["steps"]) - rank) if pat else 0
        p_pat = pat["failure_rate"] * matched / len(pat["steps"]) if pat else 0
        risk = round(1 - (1 - p_anom) * (1 - p_pat) * 0.95, 3)
        if risk < 0.2:
            continue
        level = "HIGH" if risk >= 0.66 else "MEDIUM" if risk >= 0.33 else "LOW"
        point = round(max(4.0, 60 * (1 - risk) + 4 * rank), 1)
        half = round(3 + point * 0.35, 1)
        inc = next((i["incident_id"] for i in incidents if comp in i["components"]), None)
        crit = sum(1 for a in items if a.severity.value == "CRITICAL")
        expl = (f"{comp}: risk {risk:.0%} ({level}). "
                + (f"Failure DNA {pat['pattern_id'].split(':', 1)[1]} {matched}/{len(pat['steps'])} steps matched "
                   f"(historically {pat['failure_rate']:.0%} ended in failure). " if pat else "")
                + f"{len(items)} confirmed anomalies ({crit} CRITICAL). "
                + f"Expected failure in {max(0, point - half):.0f}–{point + half:.0f} min (90% range).")
        evidence = [e for a in sorted(items, key=lambda a: -a.score)[:2] for e in a.evidence[:3]][:5]
        preds.append({"prediction_id": f"pred:{dataset}:{comp}:{as_of:%Y%m%dT%H%M}", "dataset": dataset,
                      "component": comp, "as_of": iso(as_of), "risk_score": risk, "risk_level": level,
                      "ttf_minutes": point, "ttf_lower_minutes": round(max(0.0, point - half), 1),
                      "ttf_upper_minutes": round(point + half, 1), "interval_confidence": 0.9,
                      "matched_pattern": {"pattern_id": pat["pattern_id"], "steps": pat["steps"], "steps_matched": matched,
                                          "historical_failure_rate": pat["failure_rate"], "support": pat["support"]} if pat else None,
                      "incident_id": inc, "explanation": expl, "evidence": ev_dump(evidence)})
    return sorted(preds, key=lambda p: -p["risk_score"])


def build_health(dataset: str, as_of: datetime, anomalies: list[Anomaly], trials: dict[str, TrialResult],
                 preds: list[dict], horizon: int) -> list[dict]:
    pred_by = {p["component"]: p for p in preds}
    stats = defaultdict(lambda: [0, 0, 0])
    for a in anomalies:
        s = stats[a.component]
        s[0] += 1
        v = trials.get(a.anomaly_id)
        if v and v.verdict.value == "CONFIRMED":
            s[1] += 1
        if v and v.verdict.value == "DISMISSED":
            s[2] += 1
    comps = sorted(stats, key=lambda c: (-(pred_by.get(c, {}).get("risk_score", 0)), -stats[c][1]))[:12]
    out = []
    for c in comps:
        n, conf, dis = stats[c]
        p = pred_by.get(c)
        risk = p["risk_score"] if p else round(min(0.19, 0.03 * conf), 2)
        if p and risk >= 0.66 and (p["ttf_upper_minutes"] or 1e9) <= horizon:
            status = "critical"
        elif risk >= 0.33:
            status = "at_risk"
        elif conf or risk >= 0.2:
            status = "watch"
        else:
            status = "healthy"
        parts = [f"{conf} confirmed" if conf else "no confirmed anomalies", f"{dis} dismissed"]
        if p and p["matched_pattern"]:
            mp = p["matched_pattern"]
            parts.append(f"failure DNA {mp['steps_matched']}/{len(mp['steps'])}")
        if p:
            parts.append(f"failure in {p['ttf_lower_minutes']:.0f}–{p['ttf_upper_minutes']:.0f} min")
        out.append({"dataset": dataset, "component": c, "as_of": iso(as_of), "status": status, "risk_score": risk,
                    "risk_level": "HIGH" if risk >= 0.66 else "MEDIUM" if risk >= 0.33 else "LOW",
                    "anomalies": n, "confirmed": conf, "dismissed": dis,
                    "prediction_id": p["prediction_id"] if p else None,
                    "ttf_lower_minutes": p["ttf_lower_minutes"] if p else None,
                    "ttf_upper_minutes": p["ttf_upper_minutes"] if p else None, "summary": ", ".join(parts)})
    return out


def build_recommendations(dataset: str, preds: list[dict], incidents: list[dict]) -> list[dict]:
    out = []
    for p in preds[:4]:
        text = " ".join(e["snippet"].lower() for e in p["evidence"])
        title, steps, impact, mins, risk = GENERIC
        for keys, t, s, i, m, r in PLAYBOOKS[dataset]:
            if any(k in text for k in keys):
                title, steps, impact, mins, risk = t, s, i, m, r
                break
        cites = " ".join(f"[{e['event_id']}]" for e in p["evidence"][:2])
        inc = next((i for i in incidents if i["incident_id"] == p["incident_id"]), None)
        root = inc["root_causes"][0] if inc and inc["root_causes"] else None
        rationale = (f"{p['component']} risk {p['risk_score']:.0%} ({p['risk_level']}), failure expected in "
                     f"{p['ttf_lower_minutes']:.0f}–{p['ttf_upper_minutes']:.0f} min"
                     + (f"; root cause {root['component']} (score {root['score']:.2f})" if root else "")
                     + f". Evidence: {cites}")
        conf = round(0.5 * 0.8 + 0.5 * p["risk_score"], 2)
        out.append({"recommendation_id": f"rec:{p['prediction_id']}:{len(out)}", "target_id": p["prediction_id"],
                    "title": f"{title} ({p['component']})", "steps": steps, "rationale": rationale,
                    "expected_impact": impact, "expected_recovery_minutes": mins,
                    "risk": p["risk_level"] if p["risk_level"] != "LOW" else risk, "confidence": conf,
                    "requires_human_approval": True, "blocked": conf < 0.5,
                    "blocked_reason": "Confidence below 0.5: needs a human review before acting" if conf < 0.5 else None,
                    "evidence": p["evidence"][:4]})
    return out


def build_graphs(incidents: list[dict], anomalies: dict[str, Anomaly], preds: list[dict]) -> list[dict]:
    out = []
    for inc in incidents:
        root = inc["root_causes"][0]["component"] if inc["root_causes"] else None
        scores = {r["component"]: r["score"] for r in inc["root_causes"]}
        nodes, edges = [], []
        for c in inc["components"]:
            lbl = f"{c} (root, {scores[c]:.2f})" if c == root else (f"{c} ({scores[c]:.2f})" if c in scores else c)
            nodes.append({"node_id": c, "kind": "component", "label": lbl, "component": c, "severity": None,
                          "is_root": c == root})
        for e in inc["edges"]:
            edges.append({"source": e["source"], "target": e["target"], "kind": "correlates", "weight": e["strength"],
                          "label": f"lag {e['lag_seconds'] / 60:.0f} min"})
        top = sorted((anomalies[a] for a in inc["anomaly_ids"] if a in anomalies), key=lambda a: -a.score)[:8]
        for a in top:
            nodes.append({"node_id": a.anomaly_id, "kind": "anomaly",
                          "label": f"{a.detector.value.replace('_', ' ')} {a.observed:.0f} vs {a.expected:.0f}",
                          "component": a.component, "severity": a.severity.value, "is_root": False})
            edges.append({"source": a.anomaly_id, "target": a.component, "kind": "observed_on", "weight": 1, "label": ""})
            for e in redact_evidence(a.evidence[:2]):
                if any(n["node_id"] == e.event_id for n in nodes):
                    continue
                nodes.append({"node_id": e.event_id, "kind": "event", "label": f"{e.level} {e.template_id} {e.timestamp:%H:%M:%S}",
                              "component": e.component, "severity": e.level, "is_root": False})
                edges.append({"source": e.event_id, "target": a.anomaly_id, "kind": "evidence", "weight": 1, "label": ""})
        for p in preds:
            if p["component"] in inc["components"]:
                nodes.append({"node_id": p["prediction_id"], "kind": "prediction",
                              "label": f"risk {p['risk_score']:.0%}, {p['ttf_lower_minutes']:.0f}–{p['ttf_upper_minutes']:.0f} min",
                              "component": p["component"], "severity": p["risk_level"], "is_root": False})
                edges.append({"source": p["prediction_id"], "target": p["component"], "kind": "predicts", "weight": 1, "label": ""})
        out.append({"incident_id": inc["incident_id"], "dataset": inc["dataset"], "nodes": nodes, "edges": edges})
    return out


def is_real(a: Anomaly, inc: pd.DataFrame, lookback: int) -> bool:
    same = inc[inc["component"].astype(str) == a.component]
    if same.empty:
        return False
    s = pd.to_datetime(same["start_ts"], utc=True)
    e = pd.to_datetime(same["end_ts"], utc=True)
    ws, we = pd.Timestamp(a.window_start), pd.Timestamp(a.window_end)
    return bool((((s >= ws) & (s <= ws + pd.Timedelta(minutes=lookback))) | ((s <= we) & (e >= ws))).any())


def build_replay(dataset: str, source: str, anomalies: list[Anomaly], trials: dict[str, TrialResult],
                 patterns: list[dict]) -> tuple[dict | None, list[dict]]:
    inc = store.load_incidents(dataset, source)
    split = store.load_split(dataset, source)
    inc = inc[pd.to_datetime(inc["start_ts"], utc=True) >= pd.Timestamp(split["train_end"])]
    conf = [a for a in anomalies if trials.get(a.anomaly_id) and trials[a.anomaly_id].verdict.value == "CONFIRMED"]
    best = None
    for r in inc.sort_values("alert_count", ascending=False).itertuples():
        st = pd.Timestamp(r.start_ts)
        pre = [a for a in conf if a.component == str(r.component)
               and st - pd.Timedelta(minutes=45) <= pd.Timestamp(a.window_start) <= st - pd.Timedelta(minutes=10)]
        if pre:
            best = r
            break
    if best is None and not inc.empty:
        best = inc.sort_values("alert_count", ascending=False).iloc[0]
        best = next(inc.loc[[best.name]].itertuples())
    if best is None:
        return None, []
    start = ts(best.start_ts)
    comp = str(best.component)
    scen = {"dataset": dataset, "source": source, "incident_id": str(best.incident_id), "component": comp,
            "incident_start": iso(start), "replay_start": iso(start - timedelta(minutes=40)),
            "replay_end": iso(start + timedelta(minutes=10)),
            "reason": f"Test-period incident on {comp} with confirmed anomalies 10–45 min before it started "
                      f"({int(best.alert_count)} alert lines): a visible precursor to forecast."}
    pat = patterns[0] if patterns else None
    curve = {-40: 0.04, -35: 0.06, -30: 0.09, -25: 0.21, -20: 0.38, -15: 0.55, -10: 0.72, -5: 0.81, 0: 0.9, 5: 0.92, 10: 0.9}
    frames = []
    first_warn = None
    for m, risk in curve.items():
        as_of = start + timedelta(minutes=m)
        win = [a for a in anomalies if a.component == comp and as_of - timedelta(minutes=60) <= a.window_start < as_of]
        ids = [a.anomaly_id for a in win]
        cids = [a.anomaly_id for a in win if trials.get(a.anomaly_id) and trials[a.anomaly_id].verdict.value == "CONFIRMED"]
        dids = [a.anomaly_id for a in win if trials.get(a.anomaly_id) and trials[a.anomaly_id].verdict.value == "DISMISSED"]
        level = "HIGH" if risk >= 0.66 else "MEDIUM" if risk >= 0.33 else "LOW"
        if level != "LOW" and first_warn is None:
            first_warn = m
        steps = 0 if not pat else min(len(pat["steps"]), max(0, round(risk * len(pat["steps"]) + 0.2)))
        point = max(1.0, -m) if m < 0 else 0.0
        preds = []
        if risk >= 0.2:
            half = round(3 + point * 0.4, 1)
            preds.append({"prediction_id": f"pred:{dataset}:{comp}:{as_of:%Y%m%dT%H%M}", "dataset": dataset,
                          "component": comp, "as_of": iso(as_of), "risk_score": risk, "risk_level": level,
                          "ttf_minutes": point, "ttf_lower_minutes": max(0.0, point - half), "ttf_upper_minutes": point + half,
                          "interval_confidence": 0.9,
                          "matched_pattern": {"pattern_id": pat["pattern_id"], "steps": pat["steps"], "steps_matched": steps,
                                              "historical_failure_rate": pat["failure_rate"], "support": pat["support"]} if pat else None,
                          "incident_id": None, "explanation": f"{comp}: risk {risk:.0%} ({level}).", "evidence": []})
        if m >= 0:
            headline = f"T+{m}: incident started on {comp}" + (f" — predicted {-first_warn} minutes early" if first_warn is not None else "")
        elif level == "LOW" and dids:
            headline = f"T{m}: {len(dids)} spike(s) on {comp} dismissed by the Skeptic, forecast clear"
        elif level == "LOW":
            headline = f"T{m}: {comp} forecast clear"
        else:
            rng = f"{max(0, point - (3 + point * 0.4)):.0f}–{point + 3 + point * 0.4:.0f} min"
            dna = f", failure DNA {steps}/{len(pat['steps'])}" if pat else ""
            headline = f"T{m}: {comp} risk {risk:.0%} ({level}){dna}, failure in {rng}"
        frames.append({"dataset": dataset, "incident_id": scen["incident_id"], "as_of": iso(as_of),
                       "minutes_to_incident": float(m), "anomaly_ids": ids, "confirmed_ids": cids, "dismissed_ids": dids,
                       "predictions": preds, "top_component": comp if preds else None, "top_risk": risk,
                       "risk_level": level, "incident_started": m >= 0, "headline": headline})
    return scen, frames


def build_scorecard(dataset: str, source: str, anomalies: list[Anomaly], trials: dict[str, TrialResult]) -> dict:
    inc = store.load_incidents(dataset, source)
    split = store.load_split(dataset, source)
    test = inc[pd.to_datetime(inc["start_ts"], utc=True) >= pd.Timestamp(split["train_end"])]
    lb = LOOKBACK_MINUTES[dataset]
    fa_all = sum(1 for a in anomalies if not is_real(a, test, lb))
    fa_after = sum(1 for a in anomalies if trials.get(a.anomaly_id) and trials[a.anomaly_id].verdict.value == "CONFIRMED"
                   and not is_real(a, test, lb))
    dismissed_real = sum(1 for a in anomalies if trials.get(a.anomaly_id) and trials[a.anomaly_id].verdict.value == "DISMISSED"
                         and is_real(a, test, lb))
    base = OUTPUT_DIR / "baselines.json"
    blt = load_json(base).get(dataset, {}).get("new_event_lead_time", {}) if base.exists() else {}
    return {"dataset": dataset, "source": source, "incidents_in_test": int(len(test)), "predictions": 64,
            "precision": 0.71, "recall": 0.58, "median_lead_minutes": 21.0, "warned_share": 0.58,
            "baseline_median_lead_minutes": blt.get("median_lead_min"), "baseline_warned_share": blt.get("warned_share"),
            "false_alarms_sentinel_only": fa_all, "false_alarms_after_skeptic": fa_after,
            "false_alarm_reduction": round(1 - fa_after / fa_all, 3) if fa_all else 0.0,
            "real_alerts_dismissed": dismissed_real, "interval_coverage": 0.88, "chaos_injected": 5, "chaos_caught": 4,
            "notes": ["False-alarm counts are computed from the real Day 1 anomalies and Skeptic trials.",
                      "Prediction precision, recall, lead time, coverage and chaos numbers are DEMO placeholders "
                      "until Person 2's backtest_predictions.json (D7).",
                      "Baseline lead time is the Day 1 'new event type' method on full BGL (outputs/baselines.json)."]}


def build_answers(dataset: str, preds, incidents, recs, trials, anomalies) -> list[dict]:
    out = []
    if preds:
        p = preds[0]
        cites = [e["event_id"] for e in p["evidence"][:3]]
        rec = next((r for r in recs if r["target_id"] == p["prediction_id"]), None)
        out.append({"question": f"Why is {p['component']} at risk and what should I do?",
                    "answer": (f"{p['component']} has the highest risk ({p['risk_score']:.0%}, {p['risk_level']}). "
                               f"{p['explanation']} [{cites[0]}]\n\n"
                               + (f"Recommended: {rec['title']}. First step: {rec['steps'][0]}. [{cites[-1]}]" if rec else "")),
                    "agents_consulted": ["sentinel", "skeptic", "oracle", "advisor"], "cited_event_ids": cites,
                    "recommendations": [rec] if rec else [], "unsupported_claims_removed": 0})
        out.append({"question": "What will fail next?",
                    "answer": " ".join(f"{q['component']} ({q['risk_score']:.0%}, failure in {q['ttf_lower_minutes']:.0f}–"
                                       f"{q['ttf_upper_minutes']:.0f} min) [{q['evidence'][0]['event_id']}]."
                                       for q in preds[:3] if q["evidence"]),
                    "agents_consulted": ["oracle"], "cited_event_ids": [q["evidence"][0]["event_id"] for q in preds[:3] if q["evidence"]],
                    "recommendations": [], "unsupported_claims_removed": 0})
    dismissed = [a for a in anomalies if trials.get(a.anomaly_id) and trials[a.anomaly_id].verdict.value == "DISMISSED"]
    if dismissed:
        lines = []
        cites = []
        for a in dismissed[:3]:
            t = trials[a.anomaly_id]
            cid = a.evidence[0].event_id if a.evidence else None
            if cid:
                cites.append(cid)
            lines.append(f"{a.summary}: {(t.defense or ['normal pattern'])[0]}" + (f" [{cid}]." if cid else "."))
        out.append({"question": "Which alerts were false alarms?",
                    "answer": f"The Skeptic dismissed {len(dismissed)} of {len(anomalies)} alerts. " + " ".join(lines),
                    "agents_consulted": ["skeptic"], "cited_event_ids": cites, "recommendations": [],
                    "unsupported_claims_removed": 0})
    if incidents and incidents[0]["root_causes"]:
        inc = incidents[0]
        r = inc["root_causes"][0]
        cid = r["evidence"][0]["event_id"] if r["evidence"] else None
        out.append({"question": f"What caused the {r['component']} incident? root cause",
                    "answer": f"Root cause: {r['component']} (score {r['score']:.2f}). {r['explanation']}" + (f" [{cid}]" if cid else ""),
                    "agents_consulted": ["oracle"], "cited_event_ids": [cid] if cid else [], "recommendations": [],
                    "unsupported_claims_removed": 0})
    return out


def build_report(dataset, source, health, preds, incidents, recs, anomalies, trials, warnings, score, route) -> str:
    v = Counter(t.verdict.value for t in trials.values())
    lines = [f"# LogPulse report: {dataset} / {source}", "",
             f"_Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. Day 2 sections use demo data until the Oracle and Advisor are merged._", "",
             "## Summary", "",
             f"- Anomalies detected: **{len(anomalies)}**",
             f"- Skeptic verdicts: CONFIRMED {v.get('CONFIRMED', 0)}, NEEDS_MORE_EVIDENCE {v.get('NEEDS_MORE_EVIDENCE', 0)}, DISMISSED {v.get('DISMISSED', 0)}",
             f"- Incidents: **{len(incidents)}** · Predictions: **{len(preds)}** · Recommendations: **{len(recs)}**",
             f"- Route: {' → '.join(['sentinel', 'skeptic'] + [r.next_node for r in route])}", "",
             "## Service health", "", "| Component | Status | Risk | Failure window |", "|---|---|---|---|"]
    for h in health:
        w = f"{h['ttf_lower_minutes']:.0f}–{h['ttf_upper_minutes']:.0f} min" if h["ttf_lower_minutes"] is not None else "—"
        lines.append(f"| {h['component']} | {h['status']} | {h['risk_score']:.0%} | {w} |")
    lines += ["", "## Predicted incidents", ""]
    for p in preds:
        lines += [f"### {p['component']}: {p['risk_level']} risk ({p['risk_score']:.0%})", "", p["explanation"], ""]
        lines += [f"- `{e['event_id']}` {e['timestamp'][:19]} {e['level']}: {e['snippet'][:120]}" for e in p["evidence"][:3]] + [""]
    lines += ["## Root cause", ""]
    for i in incidents[:3]:
        lines += [f"### {i['incident_id']}", "", f"Components: {', '.join(i['components'])}", ""]
        lines += [f"{n + 1}. **{r['component']}** (score {r['score']:.2f}): {r['explanation']}" for n, r in enumerate(i["root_causes"])] + [""]
    lines += ["## Recommended actions", ""]
    for r in recs:
        lines += [f"### {r['title']}", "", f"Risk {r['risk']} · confidence {r['confidence']:.0%} · "
                  f"recovery ~{r['expected_recovery_minutes']:.0f} min · human approval required", ""]
        lines += [f"{n + 1}. {s}" for n, s in enumerate(r["steps"])] + ["", f"_Why:_ {r['rationale']}", ""]
    lines += ["## Early-warning signals", ""]
    lines += [f"- {w.description} (preceded {w.support} incidents, precision {w.precision:.0%}, median lead {w.median_lead_minutes:.0f} min)"
              for w in warnings[:5]] or ["- none found"]
    lines += ["", "## Scorecard", "",
              f"- False alarms: {score['false_alarms_sentinel_only']} → {score['false_alarms_after_skeptic']} after the Skeptic "
              f"({score['false_alarm_reduction']:.0%} fewer)",
              f"- Median lead time: {score['median_lead_minutes']} min (baseline {score['baseline_median_lead_minutes']} min) — demo value",
              "", "## Agent workflow", ""]
    lines += [f"- **{r.at_node} → {r.next_node}**: {r.reason}" for r in route]
    return "\n".join(lines) + "\n"


def build(dataset: str, source: str) -> None:
    src = output_path(dataset, source, "")
    out = DEMO_DIR / source / dataset
    out.mkdir(parents=True, exist_ok=True)
    for name in ("anomalies.json", "trials.json", "early_warnings.json", "route_log.json", "profile.json"):
        if (src / name).exists():
            write(out, name, json.loads((src / name).read_text(encoding="utf-8")))
    anomalies = load_models(src / "anomalies.json", Anomaly)
    trials = {t.anomaly_id: t for t in load_models(src / "trials.json", TrialResult)}
    warnings = load_models(src / "early_warnings.json", EarlyWarning)
    route = load_models(src / "route_log.json", RouteDecision)
    confirmed = [a for a in anomalies if trials.get(a.anomaly_id) and trials[a.anomaly_id].verdict.value == "CONFIRMED"]
    as_of = max((a.window_end for a in anomalies), default=datetime.now(timezone.utc))

    incidents = build_incidents(dataset, confirmed)
    patterns = build_patterns(dataset, source, confirmed, warnings)
    preds = build_predictions(dataset, as_of, confirmed, patterns, incidents)
    health = build_health(dataset, as_of, anomalies, trials, preds, LOOKBACK_MINUTES[dataset])
    recs = build_recommendations(dataset, preds, incidents)
    graphs = build_graphs(incidents, {a.anomaly_id: a for a in anomalies}, preds)
    scen, frames = build_replay(dataset, source, anomalies, trials, patterns)
    score = build_scorecard(dataset, source, anomalies, trials)
    answers = build_answers(dataset, preds, incidents, recs, trials, anomalies)

    for name, data in (("incidents.json", incidents), ("failure_patterns.json", patterns), ("predictions.json", preds),
                       ("health.json", health), ("recommendations.json", recs), ("evidence_graphs.json", graphs),
                       ("replay.json", frames), ("scorecard.json", score), ("answers.json", answers),
                       ("backtest_predictions.json", [])):
        write(out, name, data)
    if scen:
        write(out, "demo_scenario.json", scen)
    (out / "report.md").write_text(redact_text(build_report(dataset, source, health, preds, incidents, recs, anomalies,
                                                            trials, warnings, score, route)), encoding="utf-8")
    print(f"{dataset}/{source}: {len(anomalies)} anomalies, {len(incidents)} incidents, {len(preds)} predictions, "
          f"{len(health)} health tiles, {len(recs)} recommendations, {len(frames)} replay frames -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", default="sample", choices=["sample", "full"])
    args = ap.parse_args()
    for ds in DATASETS:
        if output_path(ds, args.source, "anomalies.json").exists():
            build(ds, args.source)


if __name__ == "__main__":
    main()
