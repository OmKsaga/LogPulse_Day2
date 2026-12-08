"""Failure DNA mining and storage for Oracle prediction (Person 2, Day 2 Phase 2)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from logpulse.config import DEFAULT_SOURCE, LOOKBACK_MINUTES, WINDOW_BY_DATASET, output_path
from logpulse.contracts import EarlyWarning, EvidenceRef, PatternMatch
from logpulse.data import store
from logpulse.io import load_models, save_models

try:
    from logpulse.contracts import FailurePattern
except ImportError:
    class FailurePattern(BaseModel):  # type: ignore[no-redef]
        """Ordered precursor sequence ("Failure DNA"); mirrored until D0 merges."""

        pattern_id: str
        dataset: str
        steps: list[str]
        step_labels: list[str]
        support: int
        failure_rate: float = Field(ge=0, le=1)
        median_lead_minutes: float
        components: list[str] = []
        examples: list[EvidenceRef] = []


MAX_STEPS = 5
MIN_SUPPORT = 3
_COMMON_WINDOW_THRESHOLD = 0.50
_MIN_FAILURE_RATE = 0.20
_MAX_PATTERNS = 50
_NS_PER_MIN = 60 * 1_000_000_000


def _to_utc_ts(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _prepare_component_streams(
    events: pd.DataFrame,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Group sorted (timestamp_ns, template_id, event_id) arrays by component."""
    if events.empty:
        return {}
    df = events.loc[events["template_id"].notna(), ["component", "timestamp", "template_id", "event_id"]].copy()
    if df.empty:
        return {}

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp")

    streams: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for comp, grp in df.groupby("component", sort=False):
        streams[str(comp)] = (
            pd.DatetimeIndex(grp["timestamp"]).as_unit("ns").asi8,
            grp["template_id"].astype(str).to_numpy(),
            grp["event_id"].astype(str).to_numpy(),
        )
    return streams


def precursor_sequences(
    events: pd.DataFrame,
    incidents: pd.DataFrame,
    lookback_minutes: int,
    dedupe: bool = True,
) -> list[tuple[str, list[str], list[str]]]:
    """Return ``(incident_id, template_ids_in_order, event_ids)`` within lookback before each incident."""
    if events.empty or incidents.empty:
        return []

    streams = _prepare_component_streams(events)
    if not streams:
        return []

    inc = incidents.copy()
    inc["start_ts"] = pd.to_datetime(inc["start_ts"], utc=True)
    inc = inc.sort_values("start_ts")
    lb_ns = int(lookback_minutes * _NS_PER_MIN)

    results: list[tuple[str, list[str], list[str]]] = []
    for row in inc.itertuples(index=False):
        inc_id = str(getattr(row, "incident_id"))
        comp = str(getattr(row, "component"))
        start_ns = int(pd.Timestamp(getattr(row, "start_ts")).value)
        stream = streams.get(comp)
        if stream is None:
            results.append((inc_id, [], []))
            continue

        ts_ns, tids, eids = stream
        lo = int(ts_ns.searchsorted(start_ns - lb_ns, side="left"))
        hi = int(ts_ns.searchsorted(start_ns, side="left"))

        out_tids: list[str] = []
        out_eids: list[str] = []
        for tid, eid in zip(tids[lo:hi], eids[lo:hi]):
            if not dedupe or not out_tids or out_tids[-1] != tid:
                out_tids.append(str(tid))
                out_eids.append(str(eid))
        results.append((inc_id, out_tids, out_eids))

    return results


def _common_templates_by_component(
    events: pd.DataFrame,
    dataset: str,
) -> dict[str, set[str]]:
    """Identify templates present in > 50% of active windows on a component."""
    if events.empty or "template_id" not in events.columns:
        return {}

    freq = WINDOW_BY_DATASET.get(dataset, "5min")
    df = events.loc[events["template_id"].notna(), ["component", "timestamp", "template_id"]].copy()
    if df.empty:
        return {}

    df["_ws"] = pd.to_datetime(df["timestamp"], utc=True).dt.floor(freq)
    comp_total_win = df.groupby("component", sort=False)["_ws"].nunique()
    tpl_win = df.groupby(["component", "template_id"], sort=False)["_ws"].nunique()

    excluded: dict[str, set[str]] = defaultdict(set)
    for (comp, tid), cnt in tpl_win.items():
        n_win = int(comp_total_win.get(comp, 0))
        if n_win >= 4 and (cnt / n_win) > _COMMON_WINDOW_THRESHOLD:
            excluded[str(comp)].add(str(tid))
    return dict(excluded)


def _contains_subsequence(seq: list[str], pattern: tuple[str, ...]) -> bool:
    idx = 0
    target_len = len(pattern)
    for tok in seq:
        if tok == pattern[idx]:
            idx += 1
            if idx == target_len:
                return True
    return False


def _mine_candidate_subsequences(
    filtered_seqs: list[list[str]],
    max_len: int,
    min_support: int,
) -> list[tuple[str, ...]]:
    """Apriori-style ordered subsequence mining for lengths 2..max_len with set-intersection pruning."""
    non_empty = [s[-40:] for s in filtered_seqs if len(s) >= 2]
    if not non_empty or max_len < 2:
        return []

    item_support: Counter[str] = Counter()
    for seq in non_empty:
        item_support.update(set(seq))

    frequent_items = [
        tid for tid, cnt in item_support.most_common(60) if cnt >= min_support
    ]
    if len(frequent_items) < 2:
        return []
    freq_set = set(frequent_items)

    trimmed = [[t for t in seq if t in freq_set] for seq in non_empty]
    trimmed = [s for s in trimmed if len(s) >= 2]

    item_seq_idxs: dict[str, set[int]] = defaultdict(set)
    for idx, seq in enumerate(trimmed):
        for t in seq:
            item_seq_idxs[t].add(idx)

    # Length 2 ordered pairs (distinct items in a pair)
    pair_seq_idxs: dict[tuple[str, str], set[int]] = defaultdict(set)
    for idx, seq in enumerate(trimmed):
        seen_pairs: set[tuple[str, str]] = set()
        n = len(seq)
        for i in range(n - 1):
            a = seq[i]
            for j in range(i + 1, n):
                b = seq[j]
                if a != b:
                    seen_pairs.add((a, b))
        for p in seen_pairs:
            pair_seq_idxs[p].add(idx)

    ranked_2 = sorted(
        ((p, idxs) for p, idxs in pair_seq_idxs.items() if len(idxs) >= min_support),
        key=lambda kv: (-len(kv[1]), kv[0]),
    )[:100]

    level_k: list[tuple[tuple[str, ...], set[int]]] = list(ranked_2)
    all_candidates: list[tuple[tuple[str, ...], int]] = [(p, len(idxs)) for p, idxs in level_k]

    for length in range(3, max_len + 1):
        if not level_k:
            break
        next_candidates: dict[tuple[str, ...], set[int]] = {}
        seen_trials: set[tuple[str, ...]] = set()
        for prefix, prefix_idxs in level_k:
            for ext in frequent_items:
                if ext == prefix[-1]:
                    continue
                cand = prefix + (ext,)
                if cand in seen_trials:
                    continue
                seen_trials.add(cand)
                overlap = prefix_idxs & item_seq_idxs[ext]
                if len(overlap) < min_support:
                    continue
                matched_idxs = {idx for idx in overlap if _contains_subsequence(trimmed[idx], cand)}
                if len(matched_idxs) >= min_support:
                    next_candidates[cand] = matched_idxs

        ranked_next = sorted(
            next_candidates.items(),
            key=lambda kv: (-len(kv[1]), kv[0]),
        )[:100]
        level_k = list(ranked_next)
        all_candidates.extend((p, len(idxs)) for p, idxs in level_k)

    all_candidates.sort(key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
    return [p for p, _ in all_candidates[:150]]


def _scan_pattern_completions(
    streams: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    pattern: tuple[str, ...],
    lookback_ns: int,
) -> list[tuple[str, int, list[str]]]:
    """Scan component streams once for non-overlapping completions within lookback_ns."""
    p_len = len(pattern)
    p_set = set(pattern)
    completions: list[tuple[str, int, list[str]]] = []

    for comp, (ts_ns, tids, eids) in streams.items():
        # Filter down to pattern tokens once via numpy mask
        mask = np.isin(tids, list(p_set))
        if not mask.any():
            continue
        f_ts = ts_ns[mask]
        f_tids = tids[mask]
        f_eids = eids[mask]

        stage = 0
        start_ns = 0
        matched_eids: list[str] = []

        for t_val, tid_val, eid_val in zip(f_ts, f_tids, f_eids):
            t_int = int(t_val)
            if stage > 0 and (t_int - start_ns) > lookback_ns:
                stage = 0
                matched_eids = []

            if tid_val == pattern[stage]:
                if stage == 0:
                    start_ns = t_int
                    matched_eids = [str(eid_val)]
                else:
                    matched_eids.append(str(eid_val))
                stage += 1
                if stage == p_len:
                    completions.append((comp, t_int, list(matched_eids)))
                    stage = 0
                    matched_eids = []
            elif stage > 0 and tid_val == pattern[0]:
                # Restart partial match at fresher start timestamp
                start_ns = t_int
                matched_eids = [str(eid_val)]
                stage = 1

    return completions


def mine_failure_patterns(
    events: pd.DataFrame,
    incidents: pd.DataFrame,
    lookback_minutes: int,
    max_len: int = MAX_STEPS,
    min_support: int = MIN_SUPPORT,
    train_end: datetime | None = None,
    templates: pd.DataFrame | None = None,
) -> list[FailurePattern]:
    """Mine Failure DNA precursor patterns from train-period events and incidents."""
    if events.empty or incidents.empty:
        return []

    ev = events.copy()
    ev["timestamp"] = pd.to_datetime(ev["timestamp"], utc=True)
    inc = incidents.copy()
    inc["start_ts"] = pd.to_datetime(inc["start_ts"], utc=True)

    if train_end is not None:
        te_ts = _to_utc_ts(train_end)
        ev = ev.loc[ev["timestamp"] < te_ts].copy()
        inc = inc.loc[inc["start_ts"] < te_ts].copy()

    if ev.empty or inc.empty:
        return []

    dataset = str(ev["dataset"].iloc[0]) if "dataset" in ev.columns else "bgl"
    excluded_by_comp = _common_templates_by_component(ev, dataset)
    inc_comp_map = {
        str(r.incident_id): str(r.component)
        for r in inc.itertuples(index=False)
    }

    raw_precursors = precursor_sequences(ev, inc, lookback_minutes=lookback_minutes, dedupe=True)
    filtered_seqs: list[list[str]] = []
    for inc_id, tids, _ in raw_precursors:
        comp = inc_comp_map.get(inc_id, "")
        excl = excluded_by_comp.get(comp, set())
        cleaned = [t for t in tids if t not in excl]
        if cleaned:
            filtered_seqs.append(cleaned)

    candidates = _mine_candidate_subsequences(
        filtered_seqs,
        max_len=max_len,
        min_support=min_support,
    )
    if not candidates:
        return []

    # Build template label map (truncated <= 80 chars)
    tpl_label_map: dict[str, str] = {}
    if templates is not None and not templates.empty:
        for row in templates.itertuples(index=False):
            tpl_label_map[str(getattr(row, "template_id"))] = str(getattr(row, "template", ""))[:80]
    elif "template" in ev.columns:
        for tid, tmpl in ev.drop_duplicates("template_id")[["template_id", "template"]].itertuples(index=False):
            tpl_label_map[str(tid)] = str(tmpl)[:80]

    # Build component -> sorted incident (start_ns, incident_id) lookup
    inc_by_comp: dict[str, tuple[np.ndarray, list[str]]] = {}
    for comp, grp in inc.sort_values("start_ts").groupby("component", sort=False):
        inc_by_comp[str(comp)] = (
            pd.DatetimeIndex(grp["start_ts"]).as_unit("ns").asi8,
            grp["incident_id"].astype(str).tolist(),
        )

    candidate_vocab = {t for pat in candidates for t in pat}
    ev_cand = ev.loc[ev["template_id"].astype(str).isin(candidate_vocab)]
    streams = _prepare_component_streams(ev_cand)
    lookback_ns = int(lookback_minutes * _NS_PER_MIN)

    scored_patterns: list[tuple[float, dict, list[str]]] = []
    for pat in candidates:
        completions = _scan_pattern_completions(streams, pat, lookback_ns=lookback_ns)
        if not completions:
            continue

        hits = 0
        matched_incidents: dict[str, float] = {}
        seen_comps: set[str] = set()
        example_eids: list[str] | None = None

        for comp, comp_ts_ns, step_eids in completions:
            inc_entry = inc_by_comp.get(comp)
            if inc_entry is None:
                continue
            inc_ts_arr, inc_ids = inc_entry
            idx = int(inc_ts_arr.searchsorted(comp_ts_ns, side="right"))
            if idx < len(inc_ts_arr):
                gap_ns = int(inc_ts_arr[idx]) - comp_ts_ns
                if 0 < gap_ns <= lookback_ns:
                    hits += 1
                    seen_comps.add(comp)
                    inc_id = inc_ids[idx]
                    lead_min = gap_ns / _NS_PER_MIN
                    if inc_id not in matched_incidents or lead_min > matched_incidents[inc_id]:
                        matched_incidents[inc_id] = lead_min
                    if example_eids is None:
                        example_eids = step_eids

        support = len(matched_incidents)
        if support < min_support:
            continue
        failure_rate = float(hits / len(completions))
        if failure_rate < _MIN_FAILURE_RATE:
            continue

        median_lead = float(np.median(list(matched_incidents.values())))
        scored_patterns.append(
            (
                failure_rate * support,
                {
                    "dataset": dataset,
                    "steps": list(pat),
                    "step_labels": [tpl_label_map.get(t, t)[:80] for t in pat],
                    "support": support,
                    "failure_rate": round(min(1.0, failure_rate), 4),
                    "median_lead_minutes": round(median_lead, 1),
                    "components": sorted(seen_comps),
                },
                example_eids or [],
            )
        )

    # Sort longest/highest-score first, then prune shorter sub-patterns subsumed by a longer one
    # with at least equal support and failure_rate (closed sequential pattern pruning).
    scored_patterns.sort(key=lambda item: (-item[0], -len(item[1]["steps"]), -item[1]["support"]))
    kept: list[tuple[float, dict, list[str]]] = []
    for item in scored_patterns:
        _, payload, _ = item
        steps_t = tuple(payload["steps"])
        subsumed = any(
            len(k_payload["steps"]) > len(steps_t)
            and k_payload["support"] >= payload["support"]
            and k_payload["failure_rate"] >= payload["failure_rate"] - 1e-6
            and _contains_subsequence(k_payload["steps"], steps_t)
            for _, k_payload, _ in kept
        )
        if not subsumed:
            kept.append(item)

    top_kept = kept[:_MAX_PATTERNS]
    needed_eids = {eid for _, _, eids in top_kept for eid in eids}
    ev_by_id = (
        ev.loc[ev["event_id"].isin(needed_eids)].set_index("event_id", drop=False)
        if needed_eids
        else ev.iloc[0:0]
    )

    patterns: list[FailurePattern] = []
    for idx, (_, payload, ex_eids) in enumerate(top_kept, start=1):
        examples: list[EvidenceRef] = []
        if ex_eids and not ev_by_id.empty:
            valid_ids = [eid for eid in ex_eids if eid in ev_by_id.index]
            if valid_ids:
                examples = store.to_evidence(ev_by_id.loc[valid_ids], max_items=len(payload["steps"]))
        patterns.append(
            FailurePattern(
                pattern_id=f"{dataset}:fp:{idx:03d}",
                examples=examples,
                **payload,
            )
        )
    return patterns


def save_patterns(dataset: str, source: str, patterns: list[FailurePattern]) -> Path:
    """Write ``failure_patterns.json`` under ``outputs/{source}/{dataset}/``."""
    return save_models(output_path(dataset, source, "failure_patterns.json"), patterns)


def load_patterns(dataset: str, source: str) -> list[FailurePattern]:
    """Load ``failure_patterns.json`` from ``outputs/{source}/{dataset}/``."""
    return load_models(output_path(dataset, source, "failure_patterns.json"), FailurePattern)


def build_patterns(dataset: str, source: str) -> list[FailurePattern]:
    """Load train-period data, mine Failure DNA patterns (with early-warning fallback), and save."""
    split = store.load_split(dataset, source)
    train_end = _to_utc_ts(split["train_end"]).to_pydatetime()

    events = store.load_events(dataset, source, end=train_end)
    incidents = store.load_incidents(dataset, source)
    templates = store.load_templates(dataset, source)
    lookback = LOOKBACK_MINUTES[dataset]

    patterns = mine_failure_patterns(
        events=events,
        incidents=incidents,
        lookback_minutes=lookback,
        max_len=MAX_STEPS,
        min_support=MIN_SUPPORT,
        train_end=train_end,
        templates=templates,
    )

    if len(patterns) < 3:
        ew_path = output_path(dataset, source, "early_warnings.json")
        early_warnings = load_models(ew_path, EarlyWarning)
        tpl_label_map = (
            {str(r.template_id): str(r.template)[:80] for r in templates.itertuples(index=False)}
            if not templates.empty
            else {}
        )
        seen_steps = {tuple(p.steps) for p in patterns}
        next_idx = len(patterns) + 1
        for ew in early_warnings:
            if len(patterns) >= 3:
                break
            if not ew.template_id or (ew.template_id,) in seen_steps:
                continue
            label = tpl_label_map.get(ew.template_id, ew.description)
            patterns.append(
                FailurePattern(
                    pattern_id=f"{dataset}:fp:{next_idx:03d}",
                    dataset=dataset,
                    steps=[ew.template_id],
                    step_labels=[f"[early-warning fallback] {label}"[:80]],
                    support=ew.support,
                    failure_rate=round(min(1.0, ew.precision), 4),
                    median_lead_minutes=ew.median_lead_minutes,
                    components=sorted({ex.component for ex in ew.examples}),
                    examples=ew.examples[:3],
                )
            )
            seen_steps.add((ew.template_id,))
            next_idx += 1

    # Secondary fallback for thin sample datasets: lower min_support to 2
    if len(patterns) < 3:
        extra = mine_failure_patterns(
            events=events,
            incidents=incidents,
            lookback_minutes=lookback,
            max_len=MAX_STEPS,
            min_support=2,
            train_end=train_end,
            templates=templates,
        )
        seen_steps = {tuple(p.steps) for p in patterns}
        next_idx = len(patterns) + 1
        for pat in extra:
            if len(patterns) >= 3:
                break
            if tuple(pat.steps) in seen_steps:
                continue
            patterns.append(
                pat.model_copy(update={"pattern_id": f"{dataset}:fp:{next_idx:03d}"})
            )
            seen_steps.add(tuple(pat.steps))
            next_idx += 1

    save_patterns(dataset, source, patterns)
    return patterns


def match_patterns(
    recent_events: pd.DataFrame,
    patterns: list[FailurePattern],
    min_steps: int = 2,
) -> list[tuple[str, PatternMatch, list[str]]]:
    """Find the longest in-order Failure DNA prefix match per component, ranked best first."""
    if recent_events.empty or not patterns:
        return []

    streams = _prepare_component_streams(recent_events)
    if not streams:
        return []

    best_per_comp: list[tuple[tuple[float, int, int], str, PatternMatch, list[str]]] = []

    for comp, (_, tids, eids) in streams.items():
        best_rank: tuple[float, int, int] | None = None
        best_match: PatternMatch | None = None
        best_eids: list[str] = []

        for pat in patterns:
            if not pat.steps:
                continue
            req_steps = min_steps if len(pat.steps) >= 2 else 1
            if len(pat.steps) < req_steps:
                continue

            stage = 0
            matched_eids: list[str] = []
            target_len = len(pat.steps)
            for tid, eid in zip(tids, eids):
                if tid == pat.steps[stage]:
                    matched_eids.append(str(eid))
                    stage += 1
                    if stage == target_len:
                        break

            if stage < req_steps:
                continue

            strength = float(pat.failure_rate * (stage / target_len))
            rank = (strength, stage, pat.support)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_match = PatternMatch(
                    pattern_id=pat.pattern_id,
                    steps=list(pat.steps),
                    steps_matched=stage,
                    historical_failure_rate=pat.failure_rate,
                    support=pat.support,
                )
                best_eids = matched_eids

        if best_rank is not None and best_match is not None:
            best_per_comp.append((best_rank, comp, best_match, best_eids))

    best_per_comp.sort(key=lambda item: (-item[0][0], -item[0][1], -item[0][2], item[1]))
    return [(comp, pm, eids) for _, comp, pm, eids in best_per_comp]


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine Failure DNA precursor patterns.")
    parser.add_argument("--dataset", required=True, choices=["bgl", "openstack"])
    parser.add_argument("--source", default=DEFAULT_SOURCE, choices=["sample", "full"])
    args = parser.parse_args()

    patterns = build_patterns(args.dataset, args.source)
    out = output_path(args.dataset, args.source, "failure_patterns.json")
    print(f"Wrote {len(patterns)} patterns to {out}")
    for pat in patterns[:5]:
        print(
            f"  {pat.pattern_id}: steps={pat.steps} support={pat.support} "
            f"failure_rate={pat.failure_rate:.2f} median_lead={pat.median_lead_minutes}m"
        )


if __name__ == "__main__":
    main()
