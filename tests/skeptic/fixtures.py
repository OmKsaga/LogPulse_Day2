"""Toy data for the Skeptic tests (Person 3).

Synthetic, fully deterministic BGL-like data so the five trial checks, the scoring and
the verdicts can be developed before the real processed data (H1/H3) and the Sentinel's
anomalies (H4) arrive. Everything follows the shared schemas in ``logpulse.contracts``.

The scenario (default ``days=7``, 5-minute windows, racks ``R00`` and ``R01``):

* **Daily rhythm**: ``event_count`` follows a sine wave (quiet at night, busy in the
  afternoon) plus noise. Warnings/errors/fatals are low-rate Poisson noise (clipped so
  the noise never looks like a spike).
* **Scheduled job** on ``R01``: every day 02:00-02:15 (3 windows) the event count jumps
  to ~400 lines (benign INFO template ``bgl_T3``, "double-hummer alignment exceptions").
* **Real precursor spikes** on ``R00`` in the *train* period (day 1 10:00 and day 3
  18:00, 4 windows each): ``error_count`` jumps to 30, and a ground-truth incident on
  ``R00`` starts 25 minutes later.
* **Test-period anomalies** (last day), returned by :func:`make_toy_anomalies` in this
  order:

  ============  ==============================  =====================================
  role          anomaly                         intended outcome
  ============  ==============================  =====================================
  real_spike    ERROR_BURST error_rate, R00,    CONFIRMED
                14:00, persists 4 windows
  daily_spike   RATE_SPIKE event_count, R01,    DISMISSED
                02:00 (the scheduled job)
  blip          RATE_SPIKE warning_count, R01,  NEEDS_MORE_EVIDENCE
                20:00, one window only
  ============  ==============================  =====================================

Expected individual check outcomes (``points_to_real``) with the default weights
(seasonality .20, precedent .30, persistence .20, corroboration .15, known_benign .15):

  ===========  ===========  ===========  ==================  =============  ============
  role         seasonality  persistence  precedent           corroboration  known_benign
  ===========  ===========  ===========  ==================  =============  ============
  real_spike   True         True         True (2/2 -> 100%)  False          True
  daily_spike  False        True         False (0%)          False          False
  blip         True         False        True, never seen    False          True
                                         (weight halved)
  ===========  ===========  ===========  ==================  =============  ============

  real_spike : 0.85 / 1.00 + 0.10 (CRITICAL)  = 0.95 -> CONFIRMED
  daily_spike: 0.20 / 1.00 + 0.05 (HIGH)      = 0.25 -> DISMISSED
  blip       : 0.50 / 0.85 + 0.00 (MEDIUM)    = 0.59 -> NEEDS_MORE_EVIDENCE

Ground truth (``make_toy_incidents``) lies entirely in the train period, as the Skeptic
is only ever allowed to see train-period incidents.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd

from logpulse.config import LOOKBACK_MINUTES, TRAIN_FRACTION
from logpulse.contracts import (
    EVENT_COLUMNS,
    INCIDENT_COLUMNS,
    METRIC_COLUMNS,
    TEMPLATE_COLUMNS,
    Anomaly,
    DetectorType,
    EvidenceRef,
    Severity,
    Verdict,
)

# --------------------------------------------------------------------------------------
# Scenario constants
# --------------------------------------------------------------------------------------

DATASET = "bgl"
WINDOW = pd.Timedelta("5min")
WINDOWS_PER_DAY = int(pd.Timedelta("1D") / WINDOW)  # 288
TOY_START = pd.Timestamp("2005-06-01 00:00:00", tz="UTC")
TOY_DAYS = 7
MIN_DAYS = 7  # precedent spikes on day 3 must fall inside the 60% train period
TOY_COMPONENTS = ("R00", "R01")
LOOKBACK = LOOKBACK_MINUTES[DATASET]  # 60 minutes
SEED = 20050601

ROLES = ("real_spike", "daily_spike", "blip")
EXPECTED_VERDICTS = {
    "real_spike": Verdict.CONFIRMED,
    "daily_spike": Verdict.DISMISSED,
    "blip": Verdict.NEEDS_MORE_EVIDENCE,
}

# Real spike (test period, last day) and its train-period precedents, all on R00.
SPIKE_COMPONENT = "R00"
SPIKE_ERROR_COUNT = 30
SPIKE_WINDOWS = 4
REAL_SPIKE_TIME = "14:00"
PRECEDENT_SPIKES = ((1, "10:00"), (3, "18:00"))  # (day index, time of day)
INCIDENT_DELAY = pd.Timedelta("25min")            # spike start -> incident start
INCIDENT_DURATION = pd.Timedelta("20min")

# Scheduled job on R01 (every day).
JOB_COMPONENT = "R01"
JOB_TIME = "02:00"
JOB_WINDOWS = 3
JOB_EVENT_COUNT = 400

# One-window blip on R01 (last day).
BLIP_COMPONENT = "R01"
BLIP_TIME = "20:00"
BLIP_TARGET_Z = 4.2      # MEDIUM severity
BLIP_QUIET_RADIUS = 3    # neighbouring windows forced to the median

# Unrelated train-period incident with no precursor (realism; far from every anomaly).
OTHER_INCIDENT = ("R01", 2, "06:00")

# Templates used in the toy data.
TEMPLATES = {
    "bgl_T1": ("instruction cache parity error corrected", "INFO"),
    "bgl_T3": ("<*> double-hummer alignment exceptions", "INFO"),
    "bgl_T7": ("generating core.<*>", "INFO"),
    "bgl_T12": ("data TLB error interrupt", "FATAL"),
    "bgl_T40": ("MidplaneSwitchController performing bit sparing on <*> bit <*>", "WARNING"),
}
REAL_SPIKE_TEMPLATE = "bgl_T12"
JOB_TEMPLATE = "bgl_T3"       # frequent INFO -> known-benign candidate
BLIP_TEMPLATE = "bgl_T40"

LEVEL_COUNT_COLUMNS = ("info_count", "warning_count", "error_count", "fatal_count")


# --------------------------------------------------------------------------------------
# Small helpers (public so tests can reuse them)
# --------------------------------------------------------------------------------------

def toy_train_end(days: int = TOY_DAYS) -> pd.Timestamp:
    """Train/test boundary, the same rule as ``split.json`` (first 60% of the time range)."""
    return TOY_START + TRAIN_FRACTION * pd.Timedelta(days=days)


def toy_end(days: int = TOY_DAYS) -> pd.Timestamp:
    return TOY_START + pd.Timedelta(days=days)


def at(day: int, hhmm: str) -> pd.Timestamp:
    """Timestamp of ``hhmm`` on toy day ``day`` (0-based)."""
    hh, mm = (int(x) for x in hhmm.split(":"))
    return TOY_START + pd.Timedelta(days=day, hours=hh, minutes=mm)


def severity_for(score: float) -> Severity:
    """Sentinel severity rule (architecture section 8.2)."""
    if score >= 8:
        return Severity.CRITICAL
    if score >= 5:
        return Severity.HIGH
    if score >= 3.5:
        return Severity.MEDIUM
    return Severity.LOW


def robust_baseline(metrics: pd.DataFrame, component: str, metric: str,
                    train_end: pd.Timestamp) -> tuple[float, float]:
    """(median, 1.4826 * MAD) of ``metric`` on ``component`` over the train period."""
    m = metrics[(metrics["component"] == component) & (metrics["window_start"] < train_end)]
    values = m[metric].astype(float).dropna().to_numpy()
    median = float(np.median(values))
    scale = 1.4826 * float(np.median(np.abs(values - median)))
    return median, max(scale, 1e-9)


def robust_z(value: float, median: float, scale: float) -> float:
    return (float(value) - median) / scale


def make_toy_split(days: int = TOY_DAYS) -> dict:
    """Same shape as ``split.json``."""
    return {
        "dataset": DATASET,
        "source": "toy",
        "start": TOY_START.isoformat(),
        "train_end": toy_train_end(days).isoformat(),
        "end": toy_end(days).isoformat(),
    }


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------

def _recompute_totals(df: pd.DataFrame, idx) -> None:
    df.loc[idx, "event_count"] = df.loc[idx, list(LEVEL_COUNT_COLUMNS)].sum(axis=1)
    ev = df.loc[idx, "event_count"].astype(float)
    bad = (df.loc[idx, "error_count"] + df.loc[idx, "fatal_count"]).astype(float)
    df.loc[idx, "error_rate"] = np.where(ev > 0, bad / ev.where(ev > 0, 1.0), 0.0)


def _window_index(df: pd.DataFrame, component: str, start: pd.Timestamp, n_windows: int):
    end = start + n_windows * WINDOW
    mask = (df["component"] == component) & (df["window_start"] >= start) & (df["window_start"] < end)
    return df.index[mask]


def _incident_specs(days: int) -> list[tuple[str, pd.Timestamp, pd.Timestamp, str]]:
    """(component, start, end, alert_type) for every ground-truth incident."""
    specs = []
    for day, hhmm in PRECEDENT_SPIKES:
        start = at(day, hhmm) + INCIDENT_DELAY
        specs.append((SPIKE_COMPONENT, start, start + INCIDENT_DURATION, "KERNDTLB"))
    comp, day, hhmm = OTHER_INCIDENT
    specs.append((comp, at(day, hhmm), at(day, hhmm) + pd.Timedelta("10min"), "KERNSTOR"))
    return sorted(specs, key=lambda s: s[1])


@lru_cache(maxsize=4)
def _build_metrics(days: int) -> pd.DataFrame:
    if days < MIN_DAYS:
        raise ValueError(f"toy scenario needs at least {MIN_DAYS} days, got {days}")
    rng = np.random.default_rng(SEED)
    n = days * WINDOWS_PER_DAY
    window_start = pd.date_range(TOY_START, periods=n, freq=WINDOW)
    hour = window_start.hour.to_numpy() + window_start.minute.to_numpy() / 60.0

    frames = []
    for component in TOY_COMPONENTS:
        base = np.round(100 + 40 * np.sin(2 * np.pi * (hour - 6) / 24) + rng.normal(0, 5, n))
        base = np.maximum(base, 20).astype("int64")
        warning = np.clip(rng.poisson(6, n), 0, 10)
        error = np.clip(rng.poisson(2, n), 0, 5)
        fatal = np.clip(rng.poisson(0.3, n), 0, 2)
        info = np.maximum(base - warning - error - fatal, 0)
        frames.append(pd.DataFrame({
            "window_start": window_start,
            "dataset": DATASET,
            "component": component,
            "event_count": 0,
            "info_count": info,
            "warning_count": warning,
            "error_count": error,
            "fatal_count": fatal,
            "error_rate": 0.0,
            "unique_templates": np.clip(rng.poisson(6, n) + 3, 1, None),
            "new_template_count": 0,
            "corrected_error_count": rng.poisson(0.5, n),
            "latency_p95_s": np.nan,
            "http_4xx_count": 0,
            "http_5xx_count": 0,
            "duration_p95_s": np.nan,
            "alert_count": 0,
        }))
    df = pd.concat(frames, ignore_index=True)
    int_cols = ["event_count", *LEVEL_COUNT_COLUMNS, "unique_templates", "new_template_count",
                "corrected_error_count", "http_4xx_count", "http_5xx_count", "alert_count"]
    df[int_cols] = df[int_cols].astype("int64")
    _recompute_totals(df, df.index)

    last_day = days - 1

    # Scheduled job on R01: earlier days a bit above 400, last day exactly 400, so the
    # last day's value is never above what the same time of day showed before.
    for day in range(days):
        idx = _window_index(df, JOB_COMPONENT, at(day, JOB_TIME), JOB_WINDOWS)
        extra = 0 if day == last_day else rng.integers(5, 30, len(idx))
        target = JOB_EVENT_COUNT + extra
        others = df.loc[idx, ["warning_count", "error_count", "fatal_count"]].sum(axis=1)
        df.loc[idx, "info_count"] = target - others
        _recompute_totals(df, idx)

    # Error spikes on R00: two train precedents and the real test-period spike.
    spike_starts = [at(d, t) for d, t in PRECEDENT_SPIKES] + [at(last_day, REAL_SPIKE_TIME)]
    for start in spike_starts:
        idx = _window_index(df, SPIKE_COMPONENT, start, SPIKE_WINDOWS)
        df.loc[idx, "error_count"] = SPIKE_ERROR_COUNT
        _recompute_totals(df, idx)

    # One-window warning blip on R01; neighbours forced to the median so it is clearly
    # a single window.
    median, scale = robust_baseline(df, BLIP_COMPONENT, "warning_count", toy_train_end(days))
    blip_start = at(last_day, BLIP_TIME)
    quiet = _window_index(df, BLIP_COMPONENT, blip_start - BLIP_QUIET_RADIUS * WINDOW,
                          2 * BLIP_QUIET_RADIUS + 1)
    df.loc[quiet, "warning_count"] = int(round(median))
    blip_idx = _window_index(df, BLIP_COMPONENT, blip_start, 1)
    df.loc[blip_idx, "warning_count"] = int(math.ceil(median + BLIP_TARGET_Z * scale))
    _recompute_totals(df, quiet)

    # Ground-truth only column: alerts during incidents (never read by the Skeptic).
    for comp, start, end, _ in _incident_specs(days):
        mask = ((df["component"] == comp) & (df["window_start"] + WINDOW > start)
                & (df["window_start"] < end))
        df.loc[mask, "alert_count"] = 5

    df = df.sort_values(["window_start", "component"], ignore_index=True)
    return df[METRIC_COLUMNS]


def make_toy_metrics(days: int = TOY_DAYS) -> pd.DataFrame:
    """``METRIC_COLUMNS`` frame: 2 racks, 5-minute windows, daily rhythm + scenario."""
    return _build_metrics(days).copy()


# --------------------------------------------------------------------------------------
# Anomalies
# --------------------------------------------------------------------------------------

def _evidence(component: str, start: pd.Timestamp, template_id: str, first_line: int,
              n: int = 3) -> list[EvidenceRef]:
    text, level = TEMPLATES[template_id]
    snippet = text.replace("<*>", "0x1f")
    return [
        EvidenceRef(
            event_id=f"{DATASET}:{first_line + k}",
            timestamp=(start + pd.Timedelta(seconds=40 * k + 7)).to_pydatetime(),
            component=component,
            template_id=template_id,
            level=level,
            snippet=snippet,
        )
        for k in range(n)
    ]


def _make_anomaly(metrics: pd.DataFrame, days: int, component: str, detector: DetectorType,
                  metric: str, start: pd.Timestamp, template_id: str, first_line: int,
                  what: str) -> Anomaly:
    row = metrics[(metrics["component"] == component) & (metrics["window_start"] == start)]
    observed = float(row[metric].iloc[0])
    median, scale = robust_baseline(metrics, component, metric, toy_train_end(days))
    score = round(robust_z(observed, median, scale), 3)
    severity = severity_for(score)
    return Anomaly(
        anomaly_id=f"{DATASET}:{detector.value}:{component}:{start:%Y%m%dT%H%M}",
        dataset=DATASET,
        component=component,
        detector=detector,
        window_start=start.to_pydatetime(),
        window_end=(start + WINDOW).to_pydatetime(),
        metric_name=metric,
        observed=observed,
        expected=median,
        score=score,
        severity=severity,
        template_ids=[template_id],
        summary=(f"{what} on {component} at {start:%Y-%m-%d %H:%M}: {metric} = {observed:g} "
                 f"vs baseline {median:g} (z = {score:.1f})."),
        evidence=_evidence(component, start, template_id, first_line),
    )


def make_toy_anomalies(days: int = TOY_DAYS) -> list[Anomaly]:
    """[real_spike, daily_spike, blip], all on the last (test-period) day. See module doc."""
    metrics = _build_metrics(days)
    last_day = days - 1
    return [
        _make_anomaly(metrics, days, SPIKE_COMPONENT, DetectorType.ERROR_BURST, "error_rate",
                      at(last_day, REAL_SPIKE_TIME), REAL_SPIKE_TEMPLATE, 900_001,
                      "Error burst"),
        _make_anomaly(metrics, days, JOB_COMPONENT, DetectorType.RATE_SPIKE, "event_count",
                      at(last_day, JOB_TIME), JOB_TEMPLATE, 900_101, "Event rate spike"),
        _make_anomaly(metrics, days, BLIP_COMPONENT, DetectorType.RATE_SPIKE, "warning_count",
                      at(last_day, BLIP_TIME), BLIP_TEMPLATE, 900_201, "Warning spike"),
    ]


def toy_anomalies_by_role(days: int = TOY_DAYS) -> dict[str, Anomaly]:
    return dict(zip(ROLES, make_toy_anomalies(days)))


# --------------------------------------------------------------------------------------
# Ground truth and templates
# --------------------------------------------------------------------------------------

def make_toy_incidents(days: int = TOY_DAYS) -> pd.DataFrame:
    """``INCIDENT_COLUMNS`` frame, train period only."""
    rows = []
    for n, (comp, start, end, alert_type) in enumerate(_incident_specs(days), start=1):
        rows.append({
            "incident_id": f"gt:{DATASET}:{n:04d}",
            "dataset": DATASET,
            "component": comp,
            "start_ts": start,
            "end_ts": end,
            "alert_count": 5 * max(1, int((end - start) / WINDOW)),
            "alert_types": [alert_type],
            "first_event_id": f"{DATASET}:{800_000 + n}",
        })
    df = pd.DataFrame(rows, columns=INCIDENT_COLUMNS)
    assert (df["start_ts"] < toy_train_end(days)).all(), "toy incidents must be train-only"
    return df


def make_toy_templates(days: int = TOY_DAYS) -> pd.DataFrame:
    """``TEMPLATE_COLUMNS`` frame for the templates used above."""
    counts = {"bgl_T1": 52_000, "bgl_T3": 61_000, "bgl_T7": 9_000, "bgl_T12": 1_200, "bgl_T40": 35}
    end = toy_end(days)
    rows = [
        {
            "template_id": tid,
            "dataset": DATASET,
            "template": text,
            "count": counts[tid],
            "first_seen": TOY_START,
            "last_seen": end - WINDOW,
            "dominant_level": level,
        }
        for tid, (text, level) in TEMPLATES.items()
    ]
    return pd.DataFrame(rows, columns=TEMPLATE_COLUMNS)


def make_toy_events(days: int = TOY_DAYS) -> pd.DataFrame:
    """``EVENT_COLUMNS`` frame covering the training period (``timestamp < toy_train_end``)."""
    train_end = toy_train_end(days)
    records: list[tuple[pd.Timestamp, str, str]] = []

    # 1. bgl_T3 (INFO, scheduled job on R01 at 02:00..02:14, 0 pre-incident occurrences): 300 lines
    for day in range(days):
        base = at(day, JOB_TIME)
        if base >= train_end:
            break
        for i in range(60):
            records.append((base + pd.Timedelta(seconds=14 * i), JOB_COMPONENT, "bgl_T3"))

    # 2. bgl_T1 (INFO, rising corrected errors right before R00 incidents + light background): 200 lines
    for day, hhmm in PRECEDENT_SPIKES:
        base = at(day, hhmm)
        for i in range(85):
            records.append((base + pd.Timedelta(seconds=15 * i), SPIKE_COMPONENT, "bgl_T1"))
    for i in range(30):
        ts = TOY_START + pd.Timedelta(hours=3 * i + 1)
        if ts < train_end:
            records.append((ts, SPIKE_COMPONENT, "bgl_T1"))

    # 3. bgl_T7 (INFO, afternoon background): 60 lines
    for day in range(4):
        base = at(day, "13:00")
        for i in range(15):
            records.append((base + pd.Timedelta(minutes=3 * i), SPIKE_COMPONENT, "bgl_T7"))

    # 4. bgl_T12 (FATAL, during the two train error spikes): 24 lines
    for day, hhmm in PRECEDENT_SPIKES:
        base = at(day, hhmm)
        for i in range(12):
            records.append((base + pd.Timedelta(seconds=90 * i + 5), SPIKE_COMPONENT, "bgl_T12"))

    # 5. bgl_T40 (WARNING, rare): 6 lines
    for day in range(3):
        base = at(day, "15:30")
        for i in range(2):
            records.append((base + pd.Timedelta(minutes=5 * i), JOB_COMPONENT, "bgl_T40"))

    records.sort(key=lambda item: item[0])
    rows = []
    for line_no, (ts, comp, tid) in enumerate(records, start=1):
        if ts >= train_end:
            continue
        tmpl_text, level = TEMPLATES[tid]
        is_fatal = level == "FATAL"
        rows.append({
            "event_id": f"{DATASET}:{line_no}",
            "dataset": DATASET,
            "line_no": line_no,
            "timestamp": ts,
            "component": comp,
            "location": f"{comp}-M0-N0-C:J00-U01",
            "source": "KERNEL",
            "level": level,
            "raw_level": level,
            "template_id": tid,
            "template": tmpl_text,
            "message": tmpl_text.replace("<*>", str(line_no)),
            "request_id": None,
            "instance_id": None,
            "latency_s": np.nan,
            "status_code": np.nan,
            "duration_s": np.nan,
            "is_alert": is_fatal,
            "alert_type": "KERNDTLB" if is_fatal else None,
        })
    df = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    df["line_no"] = df["line_no"].astype("int64")
    return df
