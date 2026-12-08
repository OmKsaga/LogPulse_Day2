"""Skeptic trial checks (Person 3).

Each check answers one question about a Sentinel anomaly and returns a ``CheckResult``.
``points_to_real=True`` means the check supports "this is a real problem";
``False`` means it supports the defence ("this is normal").

All 5 checks (Phases 2–4):

* :func:`check_seasonality`: "Does this happen every day at this hour?"
* :func:`check_persistence`: "Is it a trend or a one-window blip?"
* :func:`check_historical_precedent`: "When we saw something like this before, did anything break?"
* :func:`check_corroboration`: "Does any other signal agree?"
* :func:`check_known_benign` (+ :func:`build_benign_templates`): "Is this a frequent, harmless template?"

Rules (architecture section 1): checks only read data through the arguments they are
given, never touch the ground-truth columns ``is_alert``, ``alert_type`` or
``alert_count`` (``LEAKY_COLUMNS``), and only consult ground-truth incidents from the
training period (``start_ts < split.train_end``).

Weights below are the defaults from the plan; Phase 5 moves them into ``weights.json``.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from logpulse.config import TRAIN_FRACTION, WINDOW_BY_DATASET
from logpulse.contracts import LEAKY_COLUMNS, Anomaly, CheckResult, DetectorType
from logpulse.io import load_json, save_json

# --------------------------------------------------------------------------------------
# Defaults
# --------------------------------------------------------------------------------------

DEFAULT_CHECK_WEIGHTS = {
    "seasonality": 0.20,
    "historical_precedent": 0.30,
    "persistence": 0.20,
    "corroboration": 0.15,
    "known_benign": 0.15,
}

# Seasonality
SEASONALITY_MAX_DAYS = {"bgl": 14, "openstack": None}  # None = every earlier day available
SEASONALITY_MIN_DAYS = 3         # fewer comparable earlier days -> cannot judge seasonality
SEASONALITY_REAL_SHARE = 0.80    # real if the observed value beat the same hour on >= 80% of days

# Persistence
PERSISTENCE_WINDOW_COUNT = 3     # windows looked at on each side of the anomaly
PERSISTENCE_MIN_NEIGHBOURS = 2   # elevated neighbours (consecutive with the anomaly) needed
PERSISTENCE_Z = 3.0              # "above baseline" = at least this many robust sigmas above it

# Historical precedent
PRECEDENT_SCORE_RATIO = 0.70     # match train windows with z >= anomaly.score * 0.70
PRECEDENT_INCIDENT_SHARE = 0.30  # real if >= 30% of past occurrences preceded an incident
NEVER_SEEN_WEIGHT_FACTOR = 0.50  # halved weight when 0 train occurrences ("never seen before")

# Corroboration
CORROBORATION_WINDOW_MINUTES = 15

# Known-benign templates
BENIGN_TOP_FRACTION = 0.20       # top 20% of training templates by frequency
BENIGN_MIN_COUNT = 2             # at least 2 occurrences so 1-off lines are never "frequent"
BENIGN_LEVELS = frozenset({"INFO", "WARNING", "WARN"})
BENIGN_VOLUME_RATIO_CAP = 1.25   # pre-incident per-window volume may not exceed 1.25x base volume

# Anomalies whose ``metric_name`` is not a metrics column are judged on a proxy column.
PROXY_METRICS = {"template": "new_template_count", "sequence": "event_count"}
DEFAULT_PROXY_METRIC = "event_count"


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------

def _ts(value) -> pd.Timestamp:
    """pandas UTC timestamp from a datetime (naive values are taken as UTC)."""
    t = pd.Timestamp(value)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _resolve_metric(anomaly: Anomaly, metrics: pd.DataFrame) -> tuple[str, bool]:
    """(column, is_proxy). Never returns a leaky column."""
    name = anomaly.metric_name
    if name in LEAKY_COLUMNS:
        raise ValueError(f"the Skeptic must not use ground-truth column {name!r}")
    if name in metrics.columns:
        return name, False
    column = PROXY_METRICS.get(name, DEFAULT_PROXY_METRIC)
    if column not in metrics.columns:
        raise KeyError(f"metrics has neither {name!r} nor the proxy column {column!r}")
    return column, True


def _component_series(metrics: pd.DataFrame, component: str, column: str) -> pd.Series:
    """Sorted float series of ``column`` for one component, indexed by ``window_start`` (UTC)."""
    m = metrics.loc[metrics["component"] == component, ["window_start", column]]
    s = pd.Series(m[column].astype(float).to_numpy(), index=pd.DatetimeIndex(m["window_start"]))
    if s.index.tz is None:
        s.index = s.index.tz_localize("UTC")
    s = s.sort_index()
    if s.index.has_duplicates:
        s = s.groupby(level=0).max()
    return s


def _window_step(anomaly: Anomaly) -> pd.Timedelta:
    step = _ts(anomaly.window_end) - _ts(anomaly.window_start)
    if step <= pd.Timedelta(0):
        step = pd.Timedelta(WINDOW_BY_DATASET.get(anomaly.dataset, "5min"))
    return step


def _robust_scale(values: np.ndarray) -> tuple[float, float]:
    """(median, 1.4826 * MAD) ignoring NaN; (nan, nan) when there is no data."""
    v = values[~np.isnan(values)]
    if v.size == 0:
        return math.nan, math.nan
    median = float(np.median(v))
    return median, 1.4826 * float(np.median(np.abs(v - median)))


def _elevation_threshold(anomaly: Anomaly, series: pd.Series, proxy: bool) -> float:
    """Value above which a window counts as "above baseline"."""
    start = _ts(anomaly.window_start)
    if not proxy and anomaly.score > 0 and anomaly.observed > anomaly.expected:
        # The Sentinel's own baseline: z = (observed - expected) / scale.
        scale = (anomaly.observed - anomaly.expected) / anomaly.score
        return anomaly.expected + PERSISTENCE_Z * scale
    median, scale = _robust_scale(series[series.index < start].to_numpy())
    if math.isnan(median):
        return math.inf
    return median + max(PERSISTENCE_Z * scale, 1.0)


def _fmt_metric(name: str) -> str:
    return name.replace("_", " ")


def _num(x: float) -> str:
    return f"{x:.0f}" if float(x).is_integer() else f"{x:.2f}"


# --------------------------------------------------------------------------------------
# Check 1: seasonality
# --------------------------------------------------------------------------------------

def check_seasonality(anomaly: Anomaly, metrics: pd.DataFrame, *,
                      max_days: Optional[int] = None,
                      min_days: int = SEASONALITY_MIN_DAYS,
                      weight: Optional[float] = None) -> CheckResult:
    """Does this happen every day at this hour?

    For each earlier day (BGL: up to 14, OpenStack: every earlier day in ``metrics``) take
    the highest value of the same metric, on the same component, in the same clock hour.
    The day is *similar* when that value reached the observed value.

    ``points_to_real=True`` when the observed value beat the same hour on at least 80% of the
    days (so it is **not** a daily pattern). ``value`` = share of earlier days that were
    similar (0..1). With fewer than ``min_days`` comparable days the check cannot rule
    seasonality out, so it points to real with ``value=None``.

    Only data before the anomaly's window is used.
    """
    w = DEFAULT_CHECK_WEIGHTS["seasonality"] if weight is None else weight
    column, proxy = _resolve_metric(anomaly, metrics)
    series = _component_series(metrics, anomaly.component, column)
    start = _ts(anomaly.window_start)
    label = _fmt_metric(column)

    observed = float(anomaly.observed)
    if proxy:  # anomaly.observed is not in the units of the proxy column
        observed = float(series.get(start, math.nan))

    if max_days is None:
        max_days = SEASONALITY_MAX_DAYS.get(anomaly.dataset)
    hour_start = start.floor("h")
    hour_label = f"{start.hour:02d}:00"

    similar = compared = 0
    if not math.isnan(observed) and len(series):
        index, values = series.index, series.to_numpy()
        first_seen = index[0]
        day = 1
        while max_days is None or day <= max_days:
            lo = hour_start - pd.Timedelta(days=day)
            if lo + pd.Timedelta("1h") <= first_seen:
                break  # no data this far back
            i0, i1 = index.searchsorted(lo), index.searchsorted(lo + pd.Timedelta("1h"))
            chunk = values[i0:i1]
            chunk = chunk[~np.isnan(chunk)]
            if chunk.size:
                compared += 1
                similar += int(chunk.max() >= observed)
            day += 1

    if compared < min_days:
        return CheckResult(
            name="seasonality", points_to_real=True, weight=w, value=None,
            detail=(f"Only {compared} earlier day(s) with data at {hour_label} (need {min_days}) "
                    f"→ a daily pattern cannot be ruled out, treated as not seasonal"),
        )

    share_similar = similar / compared
    real = (1.0 - share_similar) >= SEASONALITY_REAL_SHARE
    if real:
        reached = "None" if similar == 0 else f"Only {similar}"
        detail = (f"{reached} of the last {compared} days reached this {label} level at "
                  f"{hour_label} → not a daily pattern")
    else:
        detail = (f"Similar {label} levels at {hour_label} on {similar} of the last {compared} "
                  f"days → looks like a scheduled job")
    return CheckResult(name="seasonality", points_to_real=real, weight=w,
                       value=round(share_similar, 4), detail=detail)


# --------------------------------------------------------------------------------------
# Check 2: persistence
# --------------------------------------------------------------------------------------

def check_persistence(anomaly: Anomaly, metrics: pd.DataFrame,
                      window_count: int = PERSISTENCE_WINDOW_COUNT, *,
                      weight: Optional[float] = None) -> CheckResult:
    """Is it a trend or a one-window blip?

    Starting at the anomaly's window, walk up to ``window_count`` windows backwards and
    forwards while the metric stays above baseline (Sentinel baseline + 3 robust sigmas).
    The run must be consecutive with the anomaly's own window.

    ``points_to_real=True`` when at least 2 neighbouring windows are elevated, so the
    anomaly spans 3 or more consecutive windows. ``value`` = number of elevated
    neighbours. A window missing from ``metrics`` counts as not elevated.

    Windows after the anomaly are read from ``metrics``, so in replay mode pass metrics
    trimmed to the replay time.
    """
    w = DEFAULT_CHECK_WEIGHTS["persistence"] if weight is None else weight
    column, proxy = _resolve_metric(anomaly, metrics)
    series = _component_series(metrics, anomaly.component, column)
    start, step = _ts(anomaly.window_start), _window_step(anomaly)
    threshold = _elevation_threshold(anomaly, series, proxy)
    label = _fmt_metric(column)

    def elevated(ts: pd.Timestamp) -> bool:
        v = series.get(ts, math.nan)
        return bool(not math.isnan(v) and v >= threshold)

    def run(direction: int) -> int:
        n = 0
        for i in range(1, window_count + 1):
            if not elevated(start + direction * i * step):
                break
            n += 1
        return n

    before, after = run(-1), run(+1)
    neighbours = before + after
    real = neighbours >= PERSISTENCE_MIN_NEIGHBOURS
    span = neighbours + 1
    minutes = span * step / pd.Timedelta("1min")

    if real:
        detail = (f"{label.capitalize()} stayed above baseline for {span} consecutive windows "
                  f"(~{_num(minutes)} min; {before} before, {after} after) → sustained trend")
    elif neighbours == 0:
        detail = (f"{label.capitalize()} was above baseline in this window only; the neighbouring "
                  f"windows are back to normal → one-window blip")
    else:
        detail = (f"{label.capitalize()} stayed above baseline for only {span} consecutive windows "
                  f"({before} before, {after} after; need {PERSISTENCE_MIN_NEIGHBOURS + 1}) "
                  f"→ short blip")
    return CheckResult(name="persistence", points_to_real=real, weight=w,
                       value=float(neighbours), detail=detail)


# --------------------------------------------------------------------------------------
# Check 3: historical precedent
# --------------------------------------------------------------------------------------

def _infer_train_end(
    metrics: pd.DataFrame,
    anomaly_start: pd.Timestamp,
    step: pd.Timedelta,
    train_end: Optional[pd.Timestamp],
) -> pd.Timestamp:
    """Resolve the train-period boundary, capped strictly before ``anomaly_start``."""
    if train_end is not None:
        return min(_ts(train_end), anomaly_start)
    if metrics.empty or "window_start" not in metrics.columns:
        return anomaly_start
    ws = pd.to_datetime(metrics["window_start"], utc=True)
    m_start = ws.min()
    m_end = ws.max() + step
    if m_end <= anomaly_start:
        # ``metrics`` already ends before the anomaly (e.g. caller passed train-only metrics).
        return m_end
    inferred = m_start + TRAIN_FRACTION * (m_end - m_start)
    return min(inferred, anomaly_start)


def _template_precedent_windows(
    events_train: pd.DataFrame,
    anomaly: Anomaly,
    cutoff: pd.Timestamp,
    step: pd.Timedelta,
) -> list[pd.Timestamp]:
    """Find train-period window timestamps containing the anomaly's template(s)."""
    required = {"timestamp", "component", "template_id"}
    if events_train.empty or not required.issubset(events_train.columns):
        return []
    target_ids = set(anomaly.template_ids)
    if not target_ids:
        return []

    ts = pd.to_datetime(events_train["timestamp"], utc=True)
    sub = events_train.loc[(ts < cutoff) & events_train["template_id"].isin(target_ids),
                           ["component", "template_id"]].copy()
    if sub.empty:
        return []
    sub["window_start"] = ts.loc[sub.index].dt.floor(step)

    if anomaly.detector == DetectorType.SEQUENCE_SURPRISE and len(target_ids) > 1:
        counts = sub.groupby(["component", "window_start"], sort=False, observed=True)["template_id"].nunique()
        matched = counts[counts >= len(target_ids)].index
        return sorted(ts_val for _, ts_val in matched)

    dedup = sub.drop_duplicates(subset=["component", "window_start"])
    return sorted(dedup["window_start"].tolist())


def _metric_precedent_windows(
    metrics: pd.DataFrame,
    column: str,
    cutoff: pd.Timestamp,
    z_threshold: float,
) -> list[pd.Timestamp]:
    """Find train-period window timestamps on any component with robust z >= ``z_threshold``."""
    if metrics.empty or column not in metrics.columns:
        return []
    ws_all = pd.to_datetime(metrics["window_start"], utc=True)
    mask_train = ws_all < cutoff
    if not mask_train.any():
        return []

    train_df = metrics.loc[mask_train, ["component", column]].copy()
    train_df["window_start"] = ws_all.loc[mask_train]

    hit_times: list[pd.Timestamp] = []
    for _, group in train_df.groupby("component", sort=False, observed=True):
        vals = group[column].astype(float).to_numpy()
        valid = vals[~np.isnan(vals)]
        if valid.size == 0:
            continue
        med = float(np.median(valid))
        scale = 1.4826 * float(np.median(np.abs(valid - med)))
        if scale <= 0.0:
            scale = float(np.std(valid))
        if scale <= 0.0:
            continue
        with np.errstate(invalid="ignore"):
            z = (vals - med) / scale
            hits = (~np.isnan(z)) & (z >= z_threshold)
        if hits.any():
            hit_times.extend(group["window_start"].iloc[np.flatnonzero(hits)].tolist())
    hit_times.sort()
    return hit_times


def check_historical_precedent(
    anomaly: Anomaly,
    metrics: pd.DataFrame,
    incidents_train: pd.DataFrame,
    lookback_minutes: int,
    *,
    train_end: Optional[pd.Timestamp] = None,
    events_train: Optional[pd.DataFrame] = None,
    weight: Optional[float] = None,
) -> CheckResult:
    """When we saw something like this before, did anything break?

    In the train period, find past windows on any component where the same metric had a
    robust z-score >= ``anomaly.score * 0.7`` (or for ``NEW_TEMPLATE`` /
    ``SEQUENCE_SURPRISE``, past train windows containing the same template id(s)).

    If >= 30% of those past occurrences were followed by a train-period incident within
    ``lookback_minutes``, ``points_to_real=True`` and ``value`` is that fraction.
    If there were 0 past occurrences, ``points_to_real=True`` with halved weight and a
    ``"never seen before"`` note (``value=None``).
    """
    if anomaly.metric_name in LEAKY_COLUMNS:
        raise ValueError(f"the Skeptic must not use ground-truth column {anomaly.metric_name!r}")

    w = DEFAULT_CHECK_WEIGHTS["historical_precedent"] if weight is None else weight
    start, step = _ts(anomaly.window_start), _window_step(anomaly)
    cutoff = _infer_train_end(metrics, start, step, train_end)
    z_threshold = max(PRECEDENT_SCORE_RATIO * float(anomaly.score), 1e-9)

    is_template_detector = anomaly.detector in (
        DetectorType.NEW_TEMPLATE,
        DetectorType.SEQUENCE_SURPRISE,
    )
    tids_label = ", ".join(anomaly.template_ids[:2]) if anomaly.template_ids else "pattern"

    if is_template_detector and events_train is not None and anomaly.template_ids:
        hit_times = _template_precedent_windows(events_train, anomaly, cutoff, step)
        subject = f"occurrence(s) of template {tids_label}"
        never_seen_detail = (
            f"Template {tids_label} was never seen before in the training period "
            f"→ novel signal, treated as real (reduced weight)"
        )
    elif anomaly.detector == DetectorType.NEW_TEMPLATE or (
        anomaly.detector == DetectorType.SEQUENCE_SURPRISE
        and anomaly.metric_name not in metrics.columns
    ):
        hit_times = []
        subject = f"occurrence(s) of template {tids_label}"
        never_seen_detail = (
            f"Template {tids_label} was never seen before in the training period "
            f"→ novel signal, treated as real (reduced weight)"
        )
    else:
        column, _ = _resolve_metric(anomaly, metrics)
        label = _fmt_metric(column)
        hit_times = _metric_precedent_windows(metrics, column, cutoff, z_threshold)
        subject = f"{label} spikes"
        never_seen_detail = (
            f"No similar {label} spike (z ≥ {z_threshold:.1f}) in the training period "
            f"→ never seen before, treated as real (reduced weight)"
        )

    total = len(hit_times)
    if total == 0:
        return CheckResult(
            name="historical_precedent",
            points_to_real=True,
            weight=round(w * NEVER_SEEN_WEIGHT_FACTOR, 4),
            value=None,
            detail=never_seen_detail,
        )

    inc_index = pd.DatetimeIndex([], tz="UTC")
    if not incidents_train.empty and "start_ts" in incidents_train.columns:
        inc_ts = pd.to_datetime(incidents_train["start_ts"], utc=True)
        inc_ts = inc_ts[inc_ts < cutoff].sort_values()
        inc_index = pd.DatetimeIndex(inc_ts)

    lookback = pd.Timedelta(minutes=lookback_minutes)
    followed = 0
    if len(inc_index):
        for t in hit_times:
            pos = int(inc_index.searchsorted(t, side="left"))
            if pos < len(inc_index) and inc_index[pos] <= t + lookback:
                followed += 1

    fraction = followed / total
    real = fraction >= PRECEDENT_INCIDENT_SHARE
    if real:
        detail = (
            f"{followed} of {total} similar {subject} in the training period "
            f"({fraction:.0%}) preceded an incident within {lookback_minutes} min "
            f"→ strong historical precedent"
        )
    elif followed == 0:
        detail = (
            f"Similar {subject} happened {total} time(s) in the training period and never "
            f"preceded an incident within {lookback_minutes} min → historically benign"
        )
    else:
        detail = (
            f"Only {followed} of {total} similar {subject} in the training period "
            f"({fraction:.0%}) preceded an incident within {lookback_minutes} min "
            f"(need ≥{PRECEDENT_INCIDENT_SHARE:.0%}) → weak precedent"
        )

    return CheckResult(
        name="historical_precedent",
        points_to_real=real,
        weight=w,
        value=round(fraction, 4),
        detail=detail,
    )


# --------------------------------------------------------------------------------------
# Check 4: corroboration
# --------------------------------------------------------------------------------------

def check_corroboration(
    anomaly: Anomaly,
    all_anomalies: list[Anomaly],
    window_minutes: int = CORROBORATION_WINDOW_MINUTES,
    *,
    weight: Optional[float] = None,
) -> CheckResult:
    """Does any other signal agree?

    ``points_to_real=True`` when at least one other anomaly within ``±window_minutes`` has
    either a different detector on the same component or any detector on another component
    (excluding adjacent windows of the exact same detector on the exact same component,
    which represent persistence rather than independent corroboration).
    ``value`` = count of corroborating anomalies.
    """
    w = DEFAULT_CHECK_WEIGHTS["corroboration"] if weight is None else weight
    a_start, a_end = _ts(anomaly.window_start), _ts(anomaly.window_end)
    tol = pd.Timedelta(minutes=window_minutes)

    corroborating: list[Anomaly] = []
    seen_signals: list[str] = []
    for other in all_anomalies:
        if other.anomaly_id == anomaly.anomaly_id:
            continue
        if other.dataset != anomaly.dataset:
            continue
        if other.component == anomaly.component and other.detector == anomaly.detector:
            continue
        o_start, o_end = _ts(other.window_start), _ts(other.window_end)
        overlaps = (o_start < a_end) and (a_start < o_end)
        if overlaps or abs(o_start - a_start) <= tol:
            corroborating.append(other)
            tag = f"{other.detector.value} on {other.component}"
            if tag not in seen_signals:
                seen_signals.append(tag)

    count = len(corroborating)
    if count == 0:
        return CheckResult(
            name="corroboration",
            points_to_real=False,
            weight=w,
            value=0.0,
            detail=(
                f"No other detector or component flagged an anomaly within "
                f"±{window_minutes} min → isolated signal"
            ),
        )

    preview = ", ".join(seen_signals[:3])
    if len(seen_signals) > 3:
        preview += f", +{len(seen_signals) - 3} more"
    noun = "anomaly" if count == 1 else "anomalies"
    return CheckResult(
        name="corroboration",
        points_to_real=True,
        weight=w,
        value=float(count),
        detail=(
            f"Corroborated by {count} nearby {noun} within ±{window_minutes} min "
            f"({preview}) → multiple signals agree"
        ),
    )


# --------------------------------------------------------------------------------------
# Check 5: known-benign templates
# --------------------------------------------------------------------------------------

def _infer_dataset_step(events_train: pd.DataFrame, templates: pd.DataFrame) -> pd.Timedelta:
    for frame in (templates, events_train):
        if not frame.empty and "dataset" in frame.columns:
            ds = str(frame["dataset"].dropna().iloc[0]) if not frame["dataset"].dropna().empty else ""
            if ds in WINDOW_BY_DATASET:
                return pd.Timedelta(WINDOW_BY_DATASET[ds])
    return pd.Timedelta("5min")


def _template_metadata(
    events_train: pd.DataFrame,
    templates: pd.DataFrame,
) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(dominant_level_by_tid, template_text_by_tid)`` without touching leaky columns."""
    level_by_tid: dict[str, str] = {}
    text_by_tid: dict[str, str] = {}

    if not templates.empty and "template_id" in templates.columns:
        for row in templates.itertuples(index=False):
            tid = str(getattr(row, "template_id"))
            if hasattr(row, "dominant_level") and pd.notna(getattr(row, "dominant_level")):
                level_by_tid[tid] = str(getattr(row, "dominant_level")).upper()
            if hasattr(row, "template") and pd.notna(getattr(row, "template")):
                text_by_tid[tid] = str(getattr(row, "template"))

    if not events_train.empty and "template_id" in events_train.columns:
        if "level" in events_train.columns:
            missing_lvl = set(events_train["template_id"].dropna().unique()) - set(level_by_tid)
            if missing_lvl:
                sub = events_train.loc[events_train["template_id"].isin(missing_lvl), ["template_id", "level"]]
                for tid, grp in sub.groupby("template_id", sort=False, observed=True):
                    modes = grp["level"].dropna().astype(str).str.upper().mode()
                    if not modes.empty:
                        level_by_tid[str(tid)] = str(modes.iloc[0])
        if "template" in events_train.columns:
            missing_txt = set(events_train["template_id"].dropna().unique()) - set(text_by_tid)
            if missing_txt:
                sub = (
                    events_train.loc[events_train["template_id"].isin(missing_txt), ["template_id", "template"]]
                    .dropna(subset=["template"])
                    .drop_duplicates(subset=["template_id"])
                )
                for row in sub.itertuples(index=False):
                    text_by_tid[str(row.template_id)] = str(row.template)

    return level_by_tid, text_by_tid


def build_benign_templates(
    events_train: pd.DataFrame,
    templates: pd.DataFrame,
    incidents_train: pd.DataFrame,
    lookback_minutes: int,
    *,
    save_path: Optional[Path] = None,
    train_end: Optional[pd.Timestamp] = None,
) -> list[str]:
    """Identify frequent, harmless templates from the training period.

    A template is benign when:
    1. It is frequent in ``events_train`` (top 20% by training count, at least 2 lines).
    2. Its ``dominant_level`` is ``INFO`` or ``WARNING``.
    3. It appears before train-period incidents (within ``lookback_minutes``) no more often
       than its base rate across active training windows.

    When ``save_path`` is provided, writes ``benign_templates.json`` containing each benign
    template's ID, text, dominant level, count, and window rates for human & UI inspection.
    """
    required = {"timestamp", "template_id"}
    if events_train.empty or not required.issubset(events_train.columns):
        if save_path is not None:
            save_json(Path(save_path), [])
        return []

    step = _infer_dataset_step(events_train, templates)
    ev_ts = pd.to_datetime(events_train["timestamp"], utc=True)
    if train_end is not None:
        cutoff = _ts(train_end)
        valid_mask = ev_ts < cutoff
        ev_sub = events_train.loc[valid_mask]
        ev_ts = ev_ts.loc[valid_mask]
    else:
        ev_sub = events_train
        cutoff = ev_ts.max() + pd.Timedelta(minutes=lookback_minutes) + step

    ev_sub = ev_sub.loc[ev_sub["template_id"].notna()]
    if ev_sub.empty:
        if save_path is not None:
            save_json(Path(save_path), [])
        return []
    ev_ts = ev_ts.loc[ev_sub.index]

    counts = ev_sub["template_id"].astype(str).value_counts()
    n_observed = len(counts)
    if n_observed == 0:
        if save_path is not None:
            save_json(Path(save_path), [])
        return []

    top_k = max(1, math.ceil(BENIGN_TOP_FRACTION * n_observed))
    count_cutoff = max(BENIGN_MIN_COUNT, int(counts.iloc[top_k - 1]))
    frequent_tids = [str(tid) for tid, cnt in counts.items() if int(cnt) >= count_cutoff]

    level_by_tid, text_by_tid = _template_metadata(ev_sub, templates)
    candidates = [
        tid for tid in frequent_tids
        if level_by_tid.get(tid, "").upper() in BENIGN_LEVELS
    ]
    if not candidates:
        if save_path is not None:
            save_json(Path(save_path), [])
        return []

    ev_win = ev_ts.dt.floor(step)
    active_windows = pd.DatetimeIndex(ev_win.unique()).sort_values()
    n_active = len(active_windows)

    pre_window_set: set[pd.Timestamp] = set()
    if not incidents_train.empty and "start_ts" in incidents_train.columns:
        inc_ts = pd.to_datetime(incidents_train["start_ts"], utc=True)
        inc_ts = inc_ts[inc_ts < cutoff].sort_values()
        inc_index = pd.DatetimeIndex(inc_ts)
        if len(inc_index):
            lookback = pd.Timedelta(minutes=lookback_minutes)
            for w in active_windows:
                pos = int(inc_index.searchsorted(w, side="right"))
                if pos < len(inc_index) and (inc_index[pos] - w) <= lookback:
                    pre_window_set.add(w)

    n_pre = len(pre_window_set)
    cand_mask = ev_sub["template_id"].astype(str).isin(set(candidates))
    cand_df = pd.DataFrame({
        "template_id": ev_sub.loc[cand_mask, "template_id"].astype(str),
        "window": ev_win.loc[cand_mask],
    })
    wins_by_tid = {tid: grp["window"] for tid, grp in cand_df.groupby("template_id", sort=False, observed=True)}

    benign_ids: list[str] = []
    records: list[dict] = []
    # Preserve deterministic order: descending train_count, then template_id ascending
    ordered_candidates = sorted(candidates, key=lambda t: (-int(counts[t]), t))
    for tid in ordered_candidates:
        tid_wins = wins_by_tid.get(tid)
        if tid_wins is None or tid_wins.empty:
            continue
        n_total_events = len(tid_wins)
        n_total_wins = int(tid_wins.nunique())
        base_win_rate = n_total_wins / n_active
        base_evt_rate = n_total_events / n_active

        if n_pre == 0:
            pre_win_rate = 0.0
            pre_evt_rate = 0.0
        else:
            in_pre = tid_wins.isin(pre_window_set)
            n_pre_events = int(in_pre.sum())
            n_pre_wins = int(tid_wins[in_pre].nunique())
            pre_win_rate = n_pre_wins / n_pre
            pre_evt_rate = n_pre_events / n_pre

        if (
            pre_win_rate <= base_win_rate + 1e-9
            and pre_evt_rate <= base_evt_rate * BENIGN_VOLUME_RATIO_CAP + 1e-9
        ):
            benign_ids.append(tid)
            records.append({
                "template_id": tid,
                "template": text_by_tid.get(tid, ""),
                "dominant_level": level_by_tid.get(tid, "INFO"),
                "train_count": int(counts[tid]),
                "base_window_rate": round(base_win_rate, 6),
                "pre_incident_window_rate": round(pre_win_rate, 6),
            })

    if save_path is not None:
        save_json(Path(save_path), records)
    return benign_ids


def load_benign_templates(path: Path) -> set[str]:
    """Load ``benign_templates.json`` (supports either dict entries or plain template IDs)."""
    p = Path(path)
    if not p.exists():
        return set()
    raw = load_json(p)
    if not isinstance(raw, list):
        return set()
    result: set[str] = set()
    for item in raw:
        if isinstance(item, str):
            result.add(item)
        elif isinstance(item, dict) and "template_id" in item:
            result.add(str(item["template_id"]))
    return result


def check_known_benign(
    anomaly: Anomaly,
    benign_templates: set[str],
    *,
    weight: Optional[float] = None,
) -> CheckResult:
    """Is this anomaly explained purely by known-benign log templates?

    ``points_to_real=False`` if the anomaly carries at least one template ID and **all** of
    its ``template_ids`` are in ``benign_templates``; otherwise ``True``.
    ``value`` = fraction of the anomaly's distinct template IDs that are known-benign
    (``None`` when ``anomaly.template_ids`` is empty).
    """
    w = DEFAULT_CHECK_WEIGHTS["known_benign"] if weight is None else weight
    # Deduplicate while preserving order
    tids = list(dict.fromkeys(anomaly.template_ids))
    if not tids:
        return CheckResult(
            name="known_benign",
            points_to_real=True,
            weight=w,
            value=None,
            detail="No template IDs attached to this anomaly → cannot attribute to a known-benign template",
        )

    benign_hits = [tid for tid in tids if tid in benign_templates]
    non_benign = [tid for tid in tids if tid not in benign_templates]
    n_benign = len(benign_hits)
    share_benign = round(n_benign / len(tids), 4)

    if not non_benign:
        if len(tids) == 1:
            detail = (
                f"Template {tids[0]} is on the known-benign list (frequent INFO/WARNING that "
                f"does not precede incidents) → likely routine noise"
            )
        else:
            preview = ", ".join(tids[:3])
            detail = (
                f"All {len(tids)} templates ({preview}) are on the known-benign list "
                f"→ likely routine noise"
            )
        return CheckResult(
            name="known_benign",
            points_to_real=False,
            weight=w,
            value=1.0,
            detail=detail,
        )

    if n_benign > 0:
        preview = ", ".join(non_benign[:3])
        detail = (
            f"Includes non-benign template(s) ({preview}) alongside {n_benign} benign "
            f"template(s) → cannot dismiss as routine noise"
        )
    elif len(tids) == 1:
        detail = f"Template {tids[0]} is not on the known-benign list → not routine background noise"
    else:
        preview = ", ".join(tids[:3])
        detail = (
            f"None of the {len(tids)} templates ({preview}) are on the known-benign list "
            f"→ not routine background noise"
        )

    return CheckResult(
        name="known_benign",
        points_to_real=True,
        weight=w,
        value=share_benign,
        detail=detail,
    )
