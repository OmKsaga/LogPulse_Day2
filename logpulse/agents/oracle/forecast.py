"""Time-to-failure feature engineering and conformal forecasting for Oracle (Person 2, Day 2)."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta
import math
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from logpulse import config
from logpulse.agents.oracle.patterns import FailurePattern, load_patterns
from logpulse.agents.sentinel.agent import load_or_fit_models
from logpulse.agents.sentinel.baseline import Baseline, expected
from logpulse.agents.sentinel.detectors import (
    _effective_z,
    detect_corrected_error_trend,
    detect_latency_spikes,
    detect_rate_spikes,
    detect_sequence_surprise,
)
from logpulse.config import LOOKBACK_MINUTES, output_path
from logpulse.contracts import Anomaly, EarlyWarning, PatternMatch
from logpulse.data import store
from logpulse.io import load_models

FEATURE_NAMES: tuple[str, ...] = (
    "pattern_steps_matched",
    "pattern_progress",
    "pattern_failure_rate",
    "pattern_median_lead",
    "event_count",
    "error_count",
    "fatal_count",
    "error_count_z",
    "new_template_count",
    "corrected_error_count",
    "corrected_error_slope",
    "active_warning_count",
    "latency_p95_s",
)

_DEFAULT_REPLAY_STEP = {"bgl": "5min", "openstack": "1min"}
_NS_PER_MIN = 60 * 1_000_000_000


def _to_utc_datetime(ts: object) -> datetime:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("UTC")
    else:
        parsed = parsed.tz_convert("UTC")
    return parsed.to_pydatetime()


def _replay_step(dataset: str) -> str:
    step_map = getattr(config, "REPLAY_STEP", _DEFAULT_REPLAY_STEP)
    return step_map.get(dataset, "5min")


def _clean_float(val: object) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if (math.isnan(f) or math.isinf(f)) else f


def _least_squares_slope(ts_ns: np.ndarray, values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    if np.all(values == values[0]):
        return 0.0
    x = (ts_ns - ts_ns[0]).astype(float) / _NS_PER_MIN
    if np.all(x == x[0]):
        return 0.0
    slope = np.polyfit(x, values.astype(float), 1)[0]
    return _clean_float(slope)


def _features_from_slice(
    component: str,
    win_df: pd.DataFrame,
    match: PatternMatch | None,
    pattern: FailurePattern | None,
    active_warnings: int,
    baseline: Baseline,
) -> dict[str, float]:
    steps_matched = float(match.steps_matched) if match is not None else 0.0
    step_total = max(1, len(match.steps)) if match is not None else 1
    progress = float(steps_matched / step_total) if match is not None else 0.0
    fail_rate = float(match.historical_failure_rate) if match is not None else 0.0
    median_lead = float(pattern.median_lead_minutes) if pattern is not None else 0.0

    if win_df.empty:
        return {
            "pattern_steps_matched": steps_matched,
            "pattern_progress": progress,
            "pattern_failure_rate": fail_rate,
            "pattern_median_lead": median_lead,
            "event_count": 0.0,
            "error_count": 0.0,
            "fatal_count": 0.0,
            "error_count_z": 0.0,
            "new_template_count": 0.0,
            "corrected_error_count": 0.0,
            "corrected_error_slope": 0.0,
            "active_warning_count": float(active_warnings),
            "latency_p95_s": 0.0,
        }

    event_count = _clean_float(win_df["event_count"].sum()) if "event_count" in win_df else 0.0
    error_count = _clean_float(win_df["error_count"].sum()) if "error_count" in win_df else 0.0
    fatal_count = _clean_float(win_df["fatal_count"].sum()) if "fatal_count" in win_df else 0.0
    new_tpl_count = _clean_float(win_df["new_template_count"].sum()) if "new_template_count" in win_df else 0.0
    ce_count = _clean_float(win_df["corrected_error_count"].sum()) if "corrected_error_count" in win_df else 0.0

    err_z = 0.0
    if "error_count" in win_df and "window_start" in win_df:
        z_vals: list[float] = []
        for ws_val, ec_val in zip(win_df["window_start"], win_df["error_count"]):
            med, mad = expected(baseline, component, "error_count", _to_utc_datetime(ws_val))
            z_vals.append(_effective_z(_clean_float(ec_val), med, mad, "error_count"))
        if z_vals:
            err_z = max(z_vals)

    ce_slope = 0.0
    if "corrected_error_count" in win_df and "window_start" in win_df and len(win_df) >= 2:
        ws_sorted = win_df.sort_values("window_start")
        ts_ns = pd.DatetimeIndex(pd.to_datetime(ws_sorted["window_start"], utc=True)).as_unit("ns").asi8
        ce_vals = pd.to_numeric(ws_sorted["corrected_error_count"], errors="coerce").fillna(0.0).to_numpy()
        ce_slope = _least_squares_slope(ts_ns, ce_vals)

    lat_val = 0.0
    if "latency_p95_s" in win_df:
        valid_lat = pd.to_numeric(win_df["latency_p95_s"], errors="coerce").dropna()
        if not valid_lat.empty:
            lat_val = _clean_float(valid_lat.mean())

    return {
        "pattern_steps_matched": _clean_float(steps_matched),
        "pattern_progress": _clean_float(progress),
        "pattern_failure_rate": _clean_float(fail_rate),
        "pattern_median_lead": _clean_float(median_lead),
        "event_count": event_count,
        "error_count": error_count,
        "fatal_count": fatal_count,
        "error_count_z": _clean_float(err_z),
        "new_template_count": new_tpl_count,
        "corrected_error_count": ce_count,
        "corrected_error_slope": ce_slope,
        "active_warning_count": _clean_float(active_warnings),
        "latency_p95_s": lat_val,
    }


def build_features(
    component: str,
    as_of: datetime,
    metrics: pd.DataFrame,
    match: PatternMatch | None,
    pattern: FailurePattern | None,
    active_warnings: int,
    baseline: Baseline,
) -> dict[str, float]:
    """Build the feature dict with exactly ``FEATURE_NAMES`` for ``component`` at ``as_of``."""
    as_of_utc = _to_utc_datetime(as_of)
    lookback_min = LOOKBACK_MINUTES.get(baseline.dataset, 60)
    win_start = pd.Timestamp(as_of_utc - timedelta(minutes=lookback_min))
    win_end = pd.Timestamp(as_of_utc)

    if metrics.empty:
        win_df = metrics
    else:
        mask = pd.Series(True, index=metrics.index)
        if "component" in metrics.columns:
            mask &= metrics["component"].astype(str) == component
        if "window_start" in metrics.columns:
            ws = pd.to_datetime(metrics["window_start"], utc=True)
            mask &= (ws >= win_start) & (ws < win_end)
        win_df = metrics.loc[mask]

    return _features_from_slice(
        component=component,
        win_df=win_df,
        match=match,
        pattern=pattern,
        active_warnings=active_warnings,
        baseline=baseline,
    )


def _match_best_on_tids(
    tids: np.ndarray,
    patterns: list[FailurePattern],
    min_steps: int = 2,
) -> tuple[PatternMatch | None, FailurePattern | None]:
    if len(tids) == 0 or not patterns:
        return None, None

    best_rank: tuple[float, int, int] | None = None
    best_pm: PatternMatch | None = None
    best_pat: FailurePattern | None = None

    for pat in patterns:
        if not pat.steps:
            continue
        req = min_steps if len(pat.steps) >= 2 else 1
        if len(pat.steps) < req:
            continue
        stage = 0
        target_len = len(pat.steps)
        for tid in tids:
            if tid == pat.steps[stage]:
                stage += 1
                if stage == target_len:
                    break
        if stage < req:
            continue
        rank = (float(pat.failure_rate * stage / target_len), stage, pat.support)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_pm = PatternMatch(
                pattern_id=pat.pattern_id,
                steps=list(pat.steps),
                steps_matched=stage,
                historical_failure_rate=pat.failure_rate,
                support=pat.support,
            )
            best_pat = pat

    return best_pm, best_pat


def _warning_anomaly_times_by_comp(
    dataset: str,
    metrics_train: pd.DataFrame,
    events_train: pd.DataFrame,
    baseline: Baseline,
    ngram_model,
    warnings: list[EarlyWarning],
) -> dict[str, np.ndarray]:
    cands: list[Anomaly] = []
    if not metrics_train.empty:
        cands.extend(detect_rate_spikes(metrics_train, baseline))
        if dataset == "bgl":
            cands.extend(detect_corrected_error_trend(metrics_train, baseline))
        elif dataset == "openstack":
            cands.extend(detect_latency_spikes(metrics_train, baseline))
    if not events_train.empty:
        cands.extend(detect_sequence_surprise(events_train, ngram_model, threshold=ngram_model.threshold))

    if warnings:
        sig_keys = {(w.detector, w.metric_name) for w in warnings if w.metric_name}
        tpl_keys = {w.template_id for w in warnings if w.template_id}
        filtered = [
            a for a in cands
            if (a.detector, a.metric_name) in sig_keys
            or any(t in tpl_keys for t in a.template_ids)
        ]
    else:
        filtered = cands

    by_comp: dict[str, list[int]] = {}
    for a in filtered:
        ts_ns = int(pd.Timestamp(_to_utc_datetime(a.window_start)).value)
        by_comp.setdefault(a.component, []).append(ts_ns)

    return {comp: np.sort(np.array(vals, dtype=np.int64)) for comp, vals in by_comp.items()}


def build_training_set(
    dataset: str,
    source: str,
    step: str | None = None,
) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    """Build ``(X, y_minutes, sample_times)`` from train-period incidents for TTF modeling."""
    split = store.load_split(dataset, source)
    train_end = _to_utc_datetime(split["train_end"])

    incidents = store.load_incidents(dataset, source)
    if incidents.empty:
        return pd.DataFrame(columns=list(FEATURE_NAMES)), np.empty(0, dtype=float), pd.Series(dtype="datetime64[ns, UTC]")

    inc = incidents.copy()
    inc["start_ts"] = pd.to_datetime(inc["start_ts"], utc=True)
    inc_train = inc.loc[inc["start_ts"] < pd.Timestamp(train_end)].sort_values("start_ts")
    if inc_train.empty:
        return pd.DataFrame(columns=list(FEATURE_NAMES)), np.empty(0, dtype=float), pd.Series(dtype="datetime64[ns, UTC]")

    metrics_train = store.load_metrics(dataset, source, end=train_end)
    events_train = store.load_events(dataset, source, end=train_end)
    patterns = load_patterns(dataset, source)
    warnings = load_models(output_path(dataset, source, "early_warnings.json"), EarlyWarning)
    baseline, ngram = load_or_fit_models(dataset, source)

    lookback_min = LOOKBACK_MINUTES[dataset]
    lookback_ns = int(lookback_min * _NS_PER_MIN)
    step_td = pd.Timedelta(step or _replay_step(dataset))
    step_min = max(1.0, step_td.total_seconds() / 60.0)
    n_offsets = max(1, int(lookback_min // step_min))

    # Pre-index metrics (as raw numpy arrays + precomputed error_count_z) and candidate-pattern events
    metrics_by_comp: dict[str, dict[str, np.ndarray]] = {}
    if not metrics_train.empty:
        m_sorted = metrics_train.copy()
        m_sorted["window_start"] = pd.to_datetime(m_sorted["window_start"], utc=True)
        m_sorted = m_sorted.sort_values("window_start")
        for comp, grp in m_sorted.groupby("component", sort=False):
            comp_str = str(comp)
            ws_dt = [ts.to_pydatetime() for ts in grp["window_start"]]
            ec_arr = pd.to_numeric(grp["error_count"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            ez_arr = np.empty(len(grp), dtype=float)
            for idx_w, (ws_d, ec_v) in enumerate(zip(ws_dt, ec_arr)):
                med, mad = expected(baseline, comp_str, "error_count", ws_d)
                ez_arr[idx_w] = _effective_z(float(ec_v), med, mad, "error_count")
            metrics_by_comp[comp_str] = {
                "ts": pd.DatetimeIndex(grp["window_start"]).as_unit("ns").asi8,
                "event_count": pd.to_numeric(grp["event_count"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
                "error_count": ec_arr,
                "fatal_count": pd.to_numeric(grp["fatal_count"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
                "error_z": ez_arr,
                "new_tpl": pd.to_numeric(grp["new_template_count"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
                "ce": pd.to_numeric(grp["corrected_error_count"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
                "lat": pd.to_numeric(grp["latency_p95_s"], errors="coerce").to_numpy(dtype=float),
            }

    events_by_comp: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pat_vocab = {t for p in patterns for t in p.steps}
    if not events_train.empty and pat_vocab:
        ev_sub = events_train.loc[events_train["template_id"].astype(str).isin(pat_vocab), ["component", "timestamp", "template_id"]].copy()
        if not ev_sub.empty:
            ev_sub["timestamp"] = pd.to_datetime(ev_sub["timestamp"], utc=True)
            ev_sub = ev_sub.sort_values("timestamp")
            for comp, grp in ev_sub.groupby("component", sort=False):
                events_by_comp[str(comp)] = (
                    pd.DatetimeIndex(grp["timestamp"]).as_unit("ns").asi8,
                    grp["template_id"].astype(str).to_numpy(),
                )

    warn_times_by_comp = _warning_anomaly_times_by_comp(
        dataset, metrics_train, events_train, baseline, ngram, warnings
    )

    feature_rows: list[dict[str, float]] = []
    targets: list[float] = []
    sample_times: list[pd.Timestamp] = []

    fallback_rows: list[tuple[dict[str, float], float, pd.Timestamp]] = []

    for row in inc_train.itertuples(index=False):
        comp = str(getattr(row, "component"))
        inc_start = pd.Timestamp(getattr(row, "start_ts"))
        inc_start_ns = int(inc_start.value)

        m_entry = metrics_by_comp.get(comp)
        e_entry = events_by_comp.get(comp)
        w_arr = warn_times_by_comp.get(comp)

        for k in range(1, n_offsets + 1):
            as_of_ts = inc_start - pd.Timedelta(minutes=k * step_min)
            as_of_ns = int(as_of_ts.value)
            lo_ns = as_of_ns - lookback_ns

            if m_entry is not None:
                m_ts = m_entry["ts"]
                m_lo = int(m_ts.searchsorted(lo_ns, side="left"))
                m_hi = int(m_ts.searchsorted(as_of_ns, side="left"))
                if m_hi > m_lo:
                    ev_c = float(m_entry["event_count"][m_lo:m_hi].sum())
                    err_c = float(m_entry["error_count"][m_lo:m_hi].sum())
                    fat_c = float(m_entry["fatal_count"][m_lo:m_hi].sum())
                    err_z = float(m_entry["error_z"][m_lo:m_hi].max())
                    new_t = float(m_entry["new_tpl"][m_lo:m_hi].sum())
                    ce_slice = m_entry["ce"][m_lo:m_hi]
                    ce_c = float(ce_slice.sum())
                    ce_slope = _least_squares_slope(m_ts[m_lo:m_hi], ce_slice)
                    lat_slice = m_entry["lat"][m_lo:m_hi]
                    lat_valid = lat_slice[~np.isnan(lat_slice)]
                    lat_v = float(lat_valid.mean()) if len(lat_valid) > 0 else 0.0
                else:
                    ev_c = err_c = fat_c = err_z = new_t = ce_c = ce_slope = lat_v = 0.0
            else:
                ev_c = err_c = fat_c = err_z = new_t = ce_c = ce_slope = lat_v = 0.0

            if e_entry is not None:
                e_ts_arr, e_tids = e_entry
                e_lo = int(e_ts_arr.searchsorted(lo_ns, side="left"))
                e_hi = int(e_ts_arr.searchsorted(as_of_ns, side="left"))
                tids_slice = e_tids[e_lo:e_hi]
            else:
                tids_slice = np.empty(0, dtype=str)

            match, pat = _match_best_on_tids(tids_slice, patterns)
            if w_arr is not None:
                w_lo = int(w_arr.searchsorted(lo_ns, side="left"))
                w_hi = int(w_arr.searchsorted(as_of_ns, side="left"))
                n_warn = int(w_hi - w_lo)
            else:
                n_warn = 0

            steps_m = float(match.steps_matched) if match is not None else 0.0
            prog = float(steps_m / max(1, len(match.steps))) if match is not None else 0.0
            frate = float(match.historical_failure_rate) if match is not None else 0.0
            mlead = float(pat.median_lead_minutes) if pat is not None else 0.0

            feats = {
                "pattern_steps_matched": _clean_float(steps_m),
                "pattern_progress": _clean_float(prog),
                "pattern_failure_rate": _clean_float(frate),
                "pattern_median_lead": _clean_float(mlead),
                "event_count": _clean_float(ev_c),
                "error_count": _clean_float(err_c),
                "fatal_count": _clean_float(fat_c),
                "error_count_z": _clean_float(err_z),
                "new_template_count": _clean_float(new_t),
                "corrected_error_count": _clean_float(ce_c),
                "corrected_error_slope": _clean_float(ce_slope),
                "active_warning_count": _clean_float(n_warn),
                "latency_p95_s": _clean_float(lat_v),
            }
            lead_min = float((inc_start_ns - as_of_ns) / _NS_PER_MIN)
            fallback_rows.append((feats, lead_min, as_of_ts))
            if feats["event_count"] > 0 or feats["pattern_steps_matched"] > 0 or n_warn > 0:
                feature_rows.append(feats)
                targets.append(lead_min)
                sample_times.append(as_of_ts)

    if len(feature_rows) < 5 and fallback_rows:
        feature_rows = [r[0] for r in fallback_rows]
        targets = [r[1] for r in fallback_rows]
        sample_times = [r[2] for r in fallback_rows]

    if not feature_rows:
        return pd.DataFrame(columns=list(FEATURE_NAMES)), np.empty(0, dtype=float), pd.Series(dtype="datetime64[ns, UTC]")

    X = pd.DataFrame(feature_rows, columns=list(FEATURE_NAMES))
    y = np.array(targets, dtype=float)
    t = pd.Series(pd.to_datetime(sample_times, utc=True), name="timestamp")

    order = np.argsort(t.astype("int64").to_numpy())
    X = X.iloc[order].reset_index(drop=True)
    y = y[order]
    t = t.iloc[order].reset_index(drop=True)
    return X, y, t


def _default_ttf_alpha() -> float:
    return float(getattr(config, "TTF_ALPHA", 0.1))


@dataclass
class TTFModel:
    model: Any
    feature_names: tuple[str, ...]
    q_hat: float
    alpha: float
    calibration_coverage: float
    n_train: int
    fallback_quantiles: tuple[float, float, float] | None = None


def fit_ttf_model(
    features: pd.DataFrame,
    targets: np.ndarray,
    alpha: float | None = None,
    times: pd.Series | None = None,
) -> TTFModel:
    """Fit a GradientBoostingRegressor with split conformal residual quantile."""
    eff_alpha = _default_ttf_alpha() if alpha is None else float(alpha)
    y = np.asarray(targets, dtype=float)
    X = features.copy()
    feature_names = tuple(X.columns)

    if len(X) != len(y):
        raise ValueError(f"features ({len(X)}) and targets ({len(y)}) length mismatch")

    if times is not None and len(X) > 1:
        t_ns = pd.to_datetime(times, utc=True).astype("int64").to_numpy()
        order = np.argsort(t_ns)
        X = X.iloc[order].reset_index(drop=True)
        y = y[order]

    X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    if len(X) < 20:
        if len(y) == 0:
            fb = (5.0, 15.0, 30.0)
            cov = 0.0
        else:
            p10, p50, p90 = np.quantile(y, [0.1, 0.5, 0.9])
            fb = (max(0.0, float(p10)), max(0.0, float(p50)), max(0.0, float(p90)))
            cov = float(np.mean((y >= fb[0]) & (y <= fb[2])))
        return TTFModel(
            model=None,
            feature_names=feature_names,
            q_hat=float(max(fb[2] - fb[1], fb[1] - fb[0])),
            alpha=eff_alpha,
            calibration_coverage=round(cov, 4),
            n_train=int(len(X)),
            fallback_quantiles=fb,
        )

    split_idx = max(10, int(0.8 * len(X)))
    if split_idx >= len(X) - 1:
        split_idx = len(X) - max(2, len(X) // 5)

    X_fit, y_fit = X.iloc[:split_idx], y[:split_idx]
    X_cal, y_cal = X.iloc[split_idx:], y[split_idx:]

    reg = GradientBoostingRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        random_state=42,
    )
    reg.fit(X_fit, y_fit)

    y_cal_hat = reg.predict(X_cal)
    residuals = np.abs(y_cal - y_cal_hat)
    n_cal = len(residuals)
    q_level = min(1.0, math.ceil((n_cal + 1) * (1.0 - eff_alpha)) / n_cal)
    q_hat = float(np.quantile(residuals, q_level, method="higher"))

    lower = np.maximum(0.0, y_cal_hat - q_hat)
    upper = y_cal_hat + q_hat
    cov = float(np.mean((y_cal >= lower) & (y_cal <= upper)))

    return TTFModel(
        model=reg,
        feature_names=feature_names,
        q_hat=round(q_hat, 4),
        alpha=eff_alpha,
        calibration_coverage=round(cov, 4),
        n_train=int(len(X)),
        fallback_quantiles=None,
    )


def predict_ttf(
    model: TTFModel,
    features: pd.DataFrame | dict[str, float],
    alpha: float | None = None,
) -> tuple[float, float, float]:
    """Return ``(point, lower, upper)`` time-to-failure estimate in minutes."""
    _ = alpha  # calibrated at fit time; kept for signature compatibility
    if model.fallback_quantiles is not None or model.model is None:
        p10, p50, p90 = model.fallback_quantiles or (5.0, 15.0, 30.0)
        point = max(0.0, float(p50))
        lower = max(0.0, min(point, float(p10)))
        upper = max(point, float(p90))
        return round(point, 2), round(lower, 2), round(upper, 2)

    if isinstance(features, dict):
        row = {name: _clean_float(features.get(name, 0.0)) for name in model.feature_names}
        df_row = pd.DataFrame([row], columns=list(model.feature_names))
    else:
        df_row = features.reindex(columns=list(model.feature_names), fill_value=0.0)
        df_row = df_row.apply(pd.to_numeric, errors="coerce").fillna(0.0).iloc[:1]

    y_hat = max(0.0, float(model.model.predict(df_row)[0]))
    lower = max(0.0, y_hat - model.q_hat)
    upper = max(y_hat, y_hat + model.q_hat)
    return round(y_hat, 2), round(lower, 2), round(upper, 2)


class _TTFUnpickler(pickle.Unpickler):
    """Ensure TTFModel pickled from __main__ still resolves to forecast.TTFModel."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "__main__" and name == "TTFModel":
            return TTFModel
        return super().find_class(module, name)


def save_ttf_model(dataset: str, source: str, model: TTFModel) -> Path:
    """Save ``TTFModel`` to ``outputs/{source}/{dataset}/ttf_model.pkl``."""
    to_save = model
    if type(model).__module__ == "__main__":
        from logpulse.agents.oracle.forecast import TTFModel as CanonicalTTFModel

        to_save = CanonicalTTFModel(
            model=model.model,
            feature_names=model.feature_names,
            q_hat=model.q_hat,
            alpha=model.alpha,
            calibration_coverage=model.calibration_coverage,
            n_train=model.n_train,
            fallback_quantiles=model.fallback_quantiles,
        )
    path = output_path(dataset, source, "ttf_model.pkl")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(to_save, f)
    return path


def load_ttf_model(dataset: str, source: str) -> TTFModel | None:
    """Load ``TTFModel`` from ``outputs/{source}/{dataset}/ttf_model.pkl`` if present."""
    path = output_path(dataset, source, "ttf_model.pkl")
    if not path.exists():
        return None
    with path.open("rb") as f:
        loaded = _TTFUnpickler(f).load()
    if not isinstance(loaded, TTFModel):
        raise TypeError(f"Expected TTFModel in {path}, got {type(loaded).__name__}")
    return loaded


def build_ttf_model(dataset: str, source: str) -> TTFModel:
    """Build training set, fit conformal TTFModel, save to disk, and return it."""
    X, y, t = build_training_set(dataset, source)
    model = fit_ttf_model(X, y, alpha=_default_ttf_alpha(), times=t)
    save_ttf_model(dataset, source, model)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and save conformal TTF model.")
    parser.add_argument("--dataset", required=True, choices=["bgl", "openstack"])
    parser.add_argument("--source", default=config.DEFAULT_SOURCE, choices=["sample", "full"])
    args = parser.parse_args()

    model = build_ttf_model(args.dataset, args.source)
    out = output_path(args.dataset, args.source, "ttf_model.pkl")
    print(
        f"Saved TTFModel to {out}: n_train={model.n_train}, "
        f"q_hat={model.q_hat:.2f}m, coverage={model.calibration_coverage:.3f}, "
        f"fallback={model.fallback_quantiles}"
    )


if __name__ == "__main__":
    main()
