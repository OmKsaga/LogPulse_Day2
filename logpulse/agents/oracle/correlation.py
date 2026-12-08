"""Cross-service and cross-component correlation for the Oracle agent (Person 3).

* :func:`group_into_incidents`: groups confirmed anomalies across components into
  ``CorrelatedIncident`` bursts bounded by ``gap_minutes`` and a 6-hour duration cap.
* :func:`trace_requests`: builds service-to-service ``CorrelationEdge`` hops from shared
  ``request_id`` or ``instance_id`` identifiers (OpenStack request tracing).
* :func:`build_correlation_graph`, :func:`graph_to_edges`, :func:`incident_edges`:
  lagged cross-correlation ``nx.DiGraph`` construction and multi-tier incident edge solver.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from importlib import import_module
from typing import Optional

import networkx as nx
import numpy as np
import pandas as pd

from logpulse.config import INCIDENT_GAP, LOOKBACK_MINUTES, WINDOW_BY_DATASET, output_path
from logpulse.contracts import LEAKY_COLUMNS, Anomaly, CorrelatedIncident, CorrelationEdge
from logpulse.io import load_models

MAX_INCIDENT_DURATION = timedelta(hours=6)
CORR_METRICS: dict[str, str] = {"bgl": "error_count", "openstack": "event_count"}
MIN_XCORR_WINDOWS = 4
BGL_MAX_LAG_CAP_MINUTES = 30


def _utc_dt(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _resolve_gap_timedelta(gap_minutes: Optional[int], dataset: str) -> timedelta:
    if gap_minutes is not None:
        return timedelta(minutes=float(gap_minutes))
    raw = INCIDENT_GAP.get(dataset, "10min")
    if isinstance(raw, (int, float)):
        return timedelta(minutes=float(raw))
    return pd.Timedelta(raw).to_pytimedelta()


def group_into_incidents(
    confirmed: list[Anomaly],
    gap_minutes: Optional[int] = None,
    dataset: Optional[str] = None,
) -> list[CorrelatedIncident]:
    """Group confirmed anomalies across components into time-contiguous ``CorrelatedIncident``s.

    Rules (person3_plan_day2.md Phase 2):
    - Default ``gap_minutes`` comes from ``INCIDENT_GAP[dataset]`` (``bgl``: 10, ``openstack``: 5).
    - Sort by ``window_start``; start a new group when the next anomaly begins strictly more
      than ``gap_minutes`` after the current group's ``end``, OR when adding the anomaly would
      cause the group's span (``end - start``) to exceed 6 hours.
    - Cross-component on purpose so failures propagating across racks or services stay unified.
    - ``components`` are ordered by first appearance; ``incident_id`` has the form
      ``inc:{dataset}:{start:%Y%m%dT%H%M}:{n}`` with ``n = 0, 1, ...`` per start minute.
    """
    if not confirmed:
        return []

    ds = dataset if dataset is not None else confirmed[0].dataset
    gap_td = _resolve_gap_timedelta(gap_minutes, ds)

    # Deduplicate by anomaly_id while normalizing timestamps and sorting deterministically
    unique_by_id: dict[str, Anomaly] = {}
    for anom in confirmed:
        unique_by_id.setdefault(anom.anomaly_id, anom)

    ordered = sorted(
        unique_by_id.values(),
        key=lambda a: (
            _utc_dt(a.window_start),
            _utc_dt(a.window_end),
            -float(a.score),
            a.component,
            a.anomaly_id,
        ),
    )

    groups: list[list[Anomaly]] = []
    cur_group: list[Anomaly] = []
    cur_start: Optional[datetime] = None
    cur_end: Optional[datetime] = None

    for anom in ordered:
        a_start = _utc_dt(anom.window_start)
        a_end = max(a_start, _utc_dt(anom.window_end))

        if not cur_group or cur_start is None or cur_end is None:
            cur_group = [anom]
            cur_start = a_start
            cur_end = a_end
            continue

        prospective_end = max(cur_end, a_end)
        exceeds_gap = (a_start - cur_end) > gap_td
        exceeds_cap = (prospective_end - cur_start) > MAX_INCIDENT_DURATION

        if exceeds_gap or exceeds_cap:
            groups.append(cur_group)
            cur_group = [anom]
            cur_start = a_start
            cur_end = a_end
        else:
            cur_group.append(anom)
            cur_end = prospective_end

    if cur_group:
        groups.append(cur_group)

    minute_counts: dict[str, int] = defaultdict(int)
    incidents: list[CorrelatedIncident] = []
    for grp in groups:
        g_start = min(_utc_dt(a.window_start) for a in grp)
        g_end = max(max(_utc_dt(a.window_start), _utc_dt(a.window_end)) for a in grp)
        minute_key = f"{g_start:%Y%m%dT%H%M}"
        seq_n = minute_counts[minute_key]
        minute_counts[minute_key] += 1

        inc_id = f"inc:{ds}:{minute_key}:{seq_n}"
        components = list(dict.fromkeys(a.component for a in grp))
        anomaly_ids = [a.anomaly_id for a in grp]

        incidents.append(
            CorrelatedIncident(
                incident_id=inc_id,
                dataset=ds,
                start=g_start,
                end=g_end,
                components=components,
                anomaly_ids=anomaly_ids,
                edges=[],
                root_causes=[],
                timeline=[],
            )
        )

    return incidents


def trace_requests(
    events: pd.DataFrame,
    ids: list[str],
    id_column: str = "request_id",
) -> list[CorrelationEdge]:
    """Trace shared request or instance IDs across services into directed ``CorrelationEdge``s.

    For each ID in ``ids``:
    1. Locate all rows in ``events`` matching ``events[id_column] == id``.
       (When ``id_column == "instance_id"`` and an instance ID directly appears in only a
       single service — as in OpenStack where ``[instance: <uuid>]`` is logged by
       ``nova-compute`` while the co-occurring ``request_id`` links ``nova-api`` — this
       automatically bridges via those co-occurring ``request_id``s.)
    2. Order the distinct services (``component``) that logged the trace by their first
       appearance timestamp ``(t_0, service_0), (t_1, service_1), ...``.
    3. Emit consecutive hops ``service_i -> service_{i+1}`` with sample lag
       ``t_{i+1} - t_i`` in seconds.

    Aggregates across all queried ``ids``:
    * ``lag_seconds`` = median lag (seconds) between first appearances across traces showing the hop.
    * ``strength`` = fraction of unique queried ``ids`` showing that hop (``0..1``).
    * ``method`` = ``"request_trace"``.
    """
    required = {"timestamp", "component", id_column}
    if events.empty or not ids or not required.issubset(events.columns):
        return []

    target_ids = [
        str(val).strip()
        for val in dict.fromkeys(ids)
        if val is not None and str(val).strip()
    ]
    if not target_ids:
        return []

    cols = ["timestamp", "component", id_column]
    has_req_bridge = id_column == "instance_id" and "request_id" in events.columns
    if has_req_bridge:
        cols.append("request_id")

    work = events.loc[events["component"].notna() & events["timestamp"].notna(), cols].copy()
    if work.empty:
        return []
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)

    target_set = set(target_ids)
    matched = work.loc[work[id_column].isin(target_set)]
    if matched.empty:
        return []

    grouped_direct = {
        str(key): grp for key, grp in matched.groupby(id_column, sort=False, observed=True)
    }

    # Pre-index request_id rows only if any instance needs the co-occurring request_id bridge
    req_lookup: dict[str, pd.DataFrame] = {}
    if has_req_bridge:
        bridged_reqs: set[str] = set()
        for tid, grp in grouped_direct.items():
            if grp["component"].nunique() < 2:
                reqs = grp["request_id"].dropna().astype(str)
                bridged_reqs.update(r for r in reqs if r.strip())
        if bridged_reqs:
            req_sub = work.loc[work["request_id"].isin(bridged_reqs)]
            req_lookup = {
                str(rk): rgrp for rk, rgrp in req_sub.groupby("request_id", sort=False, observed=True)
            }

    def _extract_hops(frame: pd.DataFrame) -> list[tuple[tuple[str, str], float]]:
        first_by_comp = (
            frame.groupby("component", sort=False, observed=True)["timestamp"]
            .min()
            .reset_index()
        )
        if len(first_by_comp) < 2:
            return []
        first_by_comp = first_by_comp.sort_values(
            by=["timestamp", "component"], kind="mergesort"
        ).reset_index(drop=True)
        comps = first_by_comp["component"].astype(str).tolist()
        times = first_by_comp["timestamp"].tolist()
        found: list[tuple[tuple[str, str], float]] = []
        for idx in range(len(comps) - 1):
            src, dst = comps[idx], comps[idx + 1]
            if src == dst:
                continue
            lag_s = max(0.0, float((times[idx + 1] - times[idx]).total_seconds()))
            found.append(((src, dst), lag_s))
        return found

    hop_lags: dict[tuple[str, str], list[float]] = defaultdict(list)
    hop_trace_ids: dict[tuple[str, str], set[str]] = defaultdict(set)

    for tid in target_ids:
        grp = grouped_direct.get(tid)
        if grp is None or grp.empty:
            continue

        if grp["component"].nunique() >= 2:
            for hop, lag_s in _extract_hops(grp):
                hop_lags[hop].append(lag_s)
                hop_trace_ids[hop].add(tid)
        elif has_req_bridge and req_lookup:
            # Trace each co-occurring request_id individually so long-lived VM background
            # contexts do not invert per-request causal hop direction or inflate lag.
            co_reqs = [
                r for r in dict.fromkeys(grp["request_id"].dropna().astype(str))
                if r in req_lookup
            ]
            per_tid_hops: dict[tuple[str, str], list[float]] = defaultdict(list)
            for req_id in co_reqs:
                for hop, lag_s in _extract_hops(req_lookup[req_id]):
                    per_tid_hops[hop].append(lag_s)
            for hop, lags in per_tid_hops.items():
                hop_lags[hop].append(float(np.median(lags)))
                hop_trace_ids[hop].add(tid)

    denom = float(len(target_ids))
    edges: list[CorrelationEdge] = []
    for hop, trace_set in hop_trace_ids.items():
        src, dst = hop
        strength = round(min(1.0, max(0.0, len(trace_set) / denom)), 4)
        median_lag = round(float(np.median(hop_lags[hop])), 4)
        edges.append(
            CorrelationEdge(
                source=src,
                target=dst,
                lag_seconds=median_lag,
                strength=strength,
                method="request_trace",
            )
        )

    edges.sort(key=lambda e: (-e.strength, e.lag_seconds, e.source, e.target))
    return edges


# --------------------------------------------------------------------------------------
# Phase 3: Lagged cross-correlation graph & incident_edges
# --------------------------------------------------------------------------------------

def _infer_window_step(index: pd.DatetimeIndex, dataset: Optional[str]) -> pd.Timedelta:
    if len(index) >= 2:
        diffs = index.to_series().diff().dropna()
        pos = diffs[diffs > pd.Timedelta(0)]
        if not pos.empty:
            return pos.min()
    if dataset and dataset in WINDOW_BY_DATASET:
        return pd.Timedelta(WINDOW_BY_DATASET[dataset])
    return pd.Timedelta("5min")


def _abs_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < MIN_XCORR_WINDOWS or y.size != x.size:
        return 0.0
    dx = x - float(np.mean(x))
    dy = y - float(np.mean(y))
    denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom <= 1e-12:
        return 0.0
    r = abs(float(np.dot(dx, dy)) / denom)
    return min(1.0, max(0.0, r))


def _first_activity_index(arr: np.ndarray) -> int:
    med = float(np.median(arr)) if arr.size else 0.0
    above = np.flatnonzero(arr > med)
    if above.size:
        return int(above[0])
    if arr.size:
        return int(np.argmax(arr))
    return 0


def build_correlation_graph(
    metrics: pd.DataFrame,
    components: list[str],
    max_lag_minutes: int,
    metric: Optional[str] = None,
    min_strength: float = 0.3,
) -> nx.DiGraph:
    """Build a directed correlation graph across ``components`` using lagged Pearson correlation.

    Adds edge ``a -> b`` when ``a``'s series leads ``b``'s series (``a[:-k]`` vs ``b[k:]``)
    with ``strength = |r| >= min_strength``, ``lag_seconds = k * window_seconds``, and
    ``method = "lagged_xcorr"``. Prefers the strongest strictly positive lag ``k >= 1`` per
    component pair, falling back to simultaneous lag ``k = 0`` only when no positive lag
    reaches ``min_strength``.
    """
    graph = nx.DiGraph()
    comps = list(dict.fromkeys(str(c) for c in components if c is not None and str(c).strip()))
    graph.add_nodes_from(comps)
    if len(comps) < 2 or metrics.empty or "window_start" not in metrics.columns or "component" not in metrics.columns:
        return graph

    ds: Optional[str] = None
    if "dataset" in metrics.columns and not metrics["dataset"].dropna().empty:
        ds = str(metrics["dataset"].dropna().iloc[0])

    col = metric if metric is not None else CORR_METRICS.get(ds or "bgl", "error_count")
    if col in LEAKY_COLUMNS:
        raise ValueError(f"build_correlation_graph must not use ground-truth column {col!r}")
    if col not in metrics.columns:
        return graph

    sub = metrics.loc[metrics["component"].astype(str).isin(set(comps)), ["window_start", "component", col]].copy()
    if sub.empty:
        return graph
    sub["window_start"] = pd.to_datetime(sub["window_start"], utc=True)
    sub["component"] = sub["component"].astype(str)
    sub[col] = sub[col].astype(float)

    piv = sub.pivot_table(index="window_start", columns="component", values=col, aggfunc="max")
    piv = piv.sort_index()
    if len(piv.index) < MIN_XCORR_WINDOWS:
        return graph

    step = _infer_window_step(pd.DatetimeIndex(piv.index), ds)
    step_seconds = max(1.0, float(step.total_seconds()))
    full_idx = pd.date_range(piv.index.min(), piv.index.max(), freq=step)
    piv = piv.reindex(full_idx).fillna(0.0)
    n_win = len(piv.index)
    if n_win < MIN_XCORR_WINDOWS:
        return graph

    max_steps = max(0, int(round((max_lag_minutes * 60.0) / step_seconds)))
    max_steps = min(max_steps, n_win - MIN_XCORR_WINDOWS)

    series_by_comp: dict[str, np.ndarray] = {
        c: piv[c].to_numpy(dtype=float) if c in piv.columns else np.zeros(n_win, dtype=float)
        for c in comps
    }
    first_act = {c: _first_activity_index(series_by_comp[c]) for c in comps}

    for i, comp_a in enumerate(comps):
        arr_a = series_by_comp[comp_a]
        for comp_b in comps[i + 1 :]:
            arr_b = series_by_comp[comp_b]

            # Evaluate strictly positive lags k = 1..max_steps in both directions
            best_pos_r = 0.0
            best_pos_edge: Optional[tuple[str, str, int]] = None
            for k in range(1, max_steps + 1):
                r_ab = _abs_pearson(arr_a[:-k], arr_b[k:])  # comp_a leads comp_b by k steps
                r_ba = _abs_pearson(arr_b[:-k], arr_a[k:])  # comp_b leads comp_a by k steps

                if r_ab >= r_ba:
                    cand_r, cand_src, cand_dst = r_ab, comp_a, comp_b
                    if abs(r_ab - r_ba) <= 1e-9 and first_act[comp_b] < first_act[comp_a]:
                        cand_src, cand_dst = comp_b, comp_a
                else:
                    cand_r, cand_src, cand_dst = r_ba, comp_b, comp_a

                if cand_r > best_pos_r + 1e-9:
                    best_pos_r = cand_r
                    best_pos_edge = (cand_src, cand_dst, k)

            if best_pos_edge is not None and best_pos_r >= min_strength:
                src, dst, k = best_pos_edge
                graph.add_edge(
                    src,
                    dst,
                    lag_seconds=round(k * step_seconds, 4),
                    strength=round(best_pos_r, 4),
                    method="lagged_xcorr",
                )
                continue

            # Fallback to simultaneous lag k = 0 only if no positive lag reached min_strength
            r0 = _abs_pearson(arr_a, arr_b)
            if r0 >= min_strength:
                src, dst = (
                    (comp_a, comp_b)
                    if first_act[comp_a] <= first_act[comp_b]
                    else (comp_b, comp_a)
                )
                graph.add_edge(
                    src,
                    dst,
                    lag_seconds=0.0,
                    strength=round(r0, 4),
                    method="lagged_xcorr",
                )

    return graph


def graph_to_edges(graph: nx.DiGraph) -> list[CorrelationEdge]:
    """Convert an ``nx.DiGraph``'s directed edges into sorted ``CorrelationEdge`` contracts."""
    edges: list[CorrelationEdge] = []
    for src, dst, attrs in graph.edges(data=True):
        method = str(attrs.get("method", "lagged_xcorr"))
        if method not in ("lagged_xcorr", "request_trace", "co_occurrence"):
            method = "lagged_xcorr"
        strength = round(min(1.0, max(0.0, float(attrs.get("strength", 0.0)))), 4)
        lag_s = round(max(0.0, float(attrs.get("lag_seconds", 0.0))), 4)
        edges.append(
            CorrelationEdge(
                source=str(src),
                target=str(dst),
                lag_seconds=lag_s,
                strength=strength,
                method=method,  # type: ignore[arg-type]
            )
        )
    edges.sort(key=lambda e: (-e.strength, e.lag_seconds, e.source, e.target))
    return edges


def _edges_to_graph(components: list[str], edges: list[CorrelationEdge]) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(components)
    for edge in edges:
        graph.add_edge(
            edge.source,
            edge.target,
            lag_seconds=edge.lag_seconds,
            strength=edge.strength,
            method=edge.method,
        )
    return graph


def _co_occurrence_edges(
    incident: CorrelatedIncident,
    metrics: pd.DataFrame,
    anomalies: list[Anomaly],
) -> list[CorrelationEdge]:
    """Short-series fallback (< 4 windows): edges from earlier-first to later-first component."""
    comps = list(dict.fromkeys(incident.components))
    if len(comps) < 2:
        return []

    inc_anom_ids = set(incident.anomaly_ids)
    inc_anoms = [a for a in anomalies if a.anomaly_id in inc_anom_ids]

    first_seen: dict[str, datetime] = {}
    peak_score: dict[str, float] = defaultdict(float)
    anom_windows: dict[str, set[datetime]] = defaultdict(set)

    for anom in inc_anoms:
        ws = _utc_dt(anom.window_start)
        anom_windows[anom.component].add(ws)
        peak_score[anom.component] = max(peak_score[anom.component], float(anom.score))
        if anom.component not in first_seen or ws < first_seen[anom.component]:
            first_seen[anom.component] = ws

    # Supplement from metrics when anomaly objects were not supplied
    if not metrics.empty and "window_start" in metrics.columns and "component" in metrics.columns:
        col = CORR_METRICS.get(incident.dataset, "error_count")
        if col not in metrics.columns:
            col = "event_count"
        ws_col = pd.to_datetime(metrics["window_start"], utc=True)
        in_inc = (ws_col >= _utc_dt(incident.start)) & (ws_col <= _utc_dt(incident.end))
        sub = metrics.loc[in_inc]
        for row in sub.itertuples(index=False):
            c = str(row.component)
            if c not in comps:
                continue
            val = float(getattr(row, col, 0.0) or 0.0)
            if val > 0:
                dt_val = _utc_dt(pd.Timestamp(row.window_start).to_pydatetime())
                anom_windows[c].add(dt_val)
                if c not in first_seen or dt_val < first_seen[c]:
                    first_seen[c] = dt_val

    default_start = _utc_dt(incident.start)
    for idx, c in enumerate(comps):
        first_seen.setdefault(c, default_start + timedelta(microseconds=idx))

    all_wins: set[datetime] = set()
    for wset in anom_windows.values():
        all_wins.update(wset)
    n_total_wins = max(1, len(all_wins))

    ordered_comps = sorted(
        comps,
        key=lambda c: (first_seen[c], -peak_score.get(c, 0.0), comps.index(c)),
    )
    edges: list[CorrelationEdge] = []
    for i, earlier in enumerate(ordered_comps):
        for later in ordered_comps[i + 1 :]:
            lag_s = round(max(0.0, (first_seen[later] - first_seen[earlier]).total_seconds()), 4)
            both = len(anom_windows[earlier] & anom_windows[later])
            if both > 0:
                strength = round(min(1.0, both / n_total_wins), 4)
            else:
                # Sequential adjacent windows in a <4-window cascade
                strength = round(1.0 / (n_total_wins + 1), 4)
            edges.append(
                CorrelationEdge(
                    source=earlier,
                    target=later,
                    lag_seconds=lag_s,
                    strength=strength,
                    method="co_occurrence",
                )
            )
    edges.sort(key=lambda e: (-e.strength, e.lag_seconds, e.source, e.target))
    return edges


def incident_edges(
    incident: CorrelatedIncident,
    dataset: str,
    source: str,
    *,
    anomalies: Optional[list[Anomaly]] = None,
) -> tuple[nx.DiGraph, list[CorrelationEdge]]:
    """Build ``(graph, edges)`` for ``incident`` using the best available correlation tier.

    1. OpenStack: request/instance tracing (``trace_requests`` with ``id_column="instance_id"``).
    2. BGL / multi-component (>= 4 metric windows): ``build_correlation_graph`` (``lagged_xcorr``).
    3. Short-series fallback (< 4 metric windows): ``co_occurrence`` from earlier-first component.
    """
    store = import_module("logpulse.data.store")
    inc_start = _utc_dt(incident.start)
    inc_end = _utc_dt(incident.end)
    lookback_min = int(LOOKBACK_MINUTES.get(dataset, 30))

    # Tier 1: OpenStack request / instance tracing
    if dataset == "openstack":
        pad = timedelta(minutes=lookback_min)
        try:
            events = store.load_events(
                dataset,
                source,
                start=inc_start - pad,
                end=inc_end + pad,
            )
        except (FileNotFoundError, OSError, ValueError):
            events = pd.DataFrame()
        if not events.empty and "timestamp" in events.columns:
            ev_ts = pd.to_datetime(events["timestamp"], utc=True)
            in_win = events.loc[(ev_ts >= inc_start) & (ev_ts <= inc_end)]
            if incident.components and "component" in in_win.columns:
                comp_win = in_win.loc[in_win["component"].astype(str).isin(set(incident.components))]
                if not comp_win.empty:
                    in_win = comp_win

            traced: list[CorrelationEdge] = []
            if "instance_id" in in_win.columns:
                inst_ids = in_win["instance_id"].dropna().astype(str).unique().tolist()
                if inst_ids:
                    traced = trace_requests(events, inst_ids, id_column="instance_id")
            if not traced and "request_id" in in_win.columns:
                req_ids = in_win["request_id"].dropna().astype(str).unique().tolist()
                if req_ids:
                    traced = trace_requests(events, req_ids, id_column="request_id")
            if traced:
                graph = _edges_to_graph(incident.components, traced)
                return graph, traced

    if len(incident.components) < 2:
        empty_graph = nx.DiGraph()
        empty_graph.add_nodes_from(incident.components)
        return empty_graph, []

    # Tier 2: Lagged cross-correlation across window metrics
    max_lag = (
        min(lookback_min, BGL_MAX_LAG_CAP_MINUTES)
        if dataset == "bgl"
        else lookback_min
    )
    pad_lag = timedelta(minutes=max_lag)
    try:
        metrics = store.load_metrics(
            dataset,
            source,
            start=inc_start - pad_lag,
            end=inc_end + pad_lag,
            components=incident.components,
        )
    except (FileNotFoundError, OSError, ValueError):
        metrics = pd.DataFrame()
    present_leaky = [c for c in LEAKY_COLUMNS if c in metrics.columns]
    if present_leaky:
        metrics = metrics.drop(columns=present_leaky)

    n_windows = int(metrics["window_start"].nunique()) if (not metrics.empty and "window_start" in metrics.columns) else 0
    if n_windows >= MIN_XCORR_WINDOWS:
        graph = build_correlation_graph(
            metrics,
            incident.components,
            max_lag_minutes=max_lag,
        )
        if dataset == "bgl" and graph.number_of_edges() == 0 and "error_rate" in metrics.columns:
            # BGL FATAL-only bursts have error_count == 0 while error_rate > 0
            alt_graph = build_correlation_graph(
                metrics,
                incident.components,
                max_lag_minutes=max_lag,
                metric="error_rate",
            )
            if alt_graph.number_of_edges() > 0:
                graph = alt_graph
        return graph, graph_to_edges(graph)

    # Tier 3: Short-series fallback (< 4 windows) -> co_occurrence
    active_anoms = anomalies
    if active_anoms is None:
        anom_file = output_path(dataset, source, "anomalies.json")
        active_anoms = load_models(anom_file, Anomaly) if anom_file.exists() else []
    co_edges = _co_occurrence_edges(incident, metrics, active_anoms)
    return _edges_to_graph(incident.components, co_edges), co_edges
