"""Sentinel anomaly detectors."""
from __future__ import annotations

import math
from datetime import datetime, timezone

import pandas as pd

from logpulse.agents.sentinel.baseline import Baseline, expected, robust_z
from logpulse.agents.sentinel.sequence_model import NGramModel
from logpulse.config import WINDOW_BY_DATASET
from logpulse.contracts import Anomaly, DetectorType, Severity

RATE_SPIKE_METRICS = ("event_count", "error_count", "fatal_count")
SCORE_THRESHOLD = 3.5


def _to_utc_datetime(ts: datetime | pd.Timestamp) -> datetime:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("UTC")
    else:
        parsed = parsed.tz_convert("UTC")
    return parsed.to_pydatetime()


def score_to_severity(score: float) -> Severity | None:
    """Map an anomaly score to Severity, or None if below emission threshold (3.5)."""
    if score >= 8.0:
        return Severity.CRITICAL
    if score >= 5.0:
        return Severity.HIGH
    if score >= SCORE_THRESHOLD:
        return Severity.MEDIUM
    return None


def make_anomaly_id(
    dataset: str,
    detector: DetectorType,
    component: str,
    window_start: datetime,
) -> str:
    """Build deterministic anomaly identifier."""
    ws = _to_utc_datetime(window_start)
    return f"{dataset}:{detector.value}:{component}:{ws:%Y%m%dT%H%M}"


def _window_end(window_start: datetime, dataset: str) -> datetime:
    freq = WINDOW_BY_DATASET.get(dataset, "5min")
    return (pd.Timestamp(_to_utc_datetime(window_start)) + pd.Timedelta(freq)).to_pydatetime()


def _effective_z(observed: float, median: float, mad: float, metric: str) -> float:
    """Compute robust_z with a scale floor when training MAD is zero.

    When training MAD > 0 and above the tiny noise floor, this equals ``robust_z``.
    When training MAD == 0, it prevents 1-unit fluctuations from blowing up to 1e6.
    """
    if math.isnan(observed) or math.isnan(median) or math.isnan(mad):
        return 0.0
    if mad > 0.0:
        if metric == "error_rate":
            scale = max(1.4826 * mad + 1e-6, 0.01)
            return float((observed - median) / scale)
        if metric == "event_count":
            scale = max(1.4826 * mad + 1e-6, 1.0)
            return float((observed - median) / scale)
        if metric == "latency_p95_s":
            scale = max(1.4826 * mad + 1e-6, 0.01)
            return float((observed - median) / scale)
        if metric == "duration_p95_s":
            scale = max(1.4826 * mad + 1e-6, 0.5)
            return float((observed - median) / scale)
        return robust_z(observed, median, mad)

    # Zero-MAD fallback scales
    if metric == "error_rate":
        return float((observed - median) / 0.02)
    if metric == "event_count":
        scale = max(1.0, 0.25 * abs(median))
        return float((observed - median) / scale)
    if metric == "latency_p95_s":
        scale = max(0.05, 0.25 * abs(median))
        return float((observed - median) / scale)
    if metric == "duration_p95_s":
        scale = max(1.0, 0.25 * abs(median))
        return float((observed - median) / scale)
    return float((observed - median) / 1.0)


def _format_rate_summary(
    component: str,
    metric: str,
    observed: float,
    expected_val: float,
    score: float,
    ws: datetime,
) -> str:
    if metric == "error_rate":
        return (
            f"{component} error_rate {observed:.1%} vs typical {expected_val:.1%} "
            f"(z={score:.1f}) at {ws:%H:%M}"
        )
    return (
        f"{component} {metric} {observed:.0f} vs typical {expected_val:.0f} "
        f"(z={score:.1f}) at {ws:%H:%M}"
    )


def detect_rate_spikes(metrics: pd.DataFrame, baseline: Baseline) -> list[Anomaly]:
    """Detect RATE_SPIKE (event/error/fatal counts) and ERROR_BURST (error_rate) anomalies."""
    if metrics.empty:
        return []

    anomalies: list[Anomaly] = []
    has_dataset_col = "dataset" in metrics.columns

    for row in metrics.itertuples(index=False):
        dataset = str(getattr(row, "dataset")) if has_dataset_col else baseline.dataset
        comp = str(getattr(row, "component"))
        ws = _to_utc_datetime(getattr(row, "window_start"))
        we = _window_end(ws, dataset)

        # 1. RATE_SPIKE across count metrics; keep strongest signal per (component, window)
        best_rate: tuple[float, str, float, float, Severity] | None = None
        for metric in RATE_SPIKE_METRICS:
            if not hasattr(row, metric):
                continue
            val = float(getattr(row, metric))
            if math.isnan(val):
                continue
            if metric == "event_count" and val < 5.0:
                continue
            if metric == "error_count" and val < 3.0:
                continue
            if metric == "fatal_count" and val < 1.0:
                continue

            med, mad = expected(baseline, comp, metric, ws)
            z = _effective_z(val, med, mad, metric)
            sev = score_to_severity(z)
            if sev is None:
                continue
            if best_rate is None or z > best_rate[0]:
                best_rate = (z, metric, val, med, sev)

        if best_rate is not None:
            z, metric, val, med, sev = best_rate
            anomalies.append(
                Anomaly(
                    anomaly_id=make_anomaly_id(dataset, DetectorType.RATE_SPIKE, comp, ws),
                    dataset=dataset,
                    component=comp,
                    detector=DetectorType.RATE_SPIKE,
                    window_start=ws,
                    window_end=we,
                    metric_name=metric,
                    observed=val,
                    expected=med,
                    score=round(z, 3),
                    severity=sev,
                    summary=_format_rate_summary(comp, metric, val, med, z, ws),
                )
            )

        # 2. ERROR_BURST on error_rate (requires error_count >= 3 to avoid small-denominator noise)
        if hasattr(row, "error_rate") and hasattr(row, "error_count"):
            err_rate = float(getattr(row, "error_rate"))
            err_count = float(getattr(row, "error_count"))
            if not math.isnan(err_rate) and not math.isnan(err_count) and err_count >= 3.0:
                med, mad = expected(baseline, comp, "error_rate", ws)
                z = _effective_z(err_rate, med, mad, "error_rate")
                sev = score_to_severity(z)
                if sev is not None:
                    anomalies.append(
                        Anomaly(
                            anomaly_id=make_anomaly_id(dataset, DetectorType.ERROR_BURST, comp, ws),
                            dataset=dataset,
                            component=comp,
                            detector=DetectorType.ERROR_BURST,
                            window_start=ws,
                            window_end=we,
                            metric_name="error_rate",
                            observed=err_rate,
                            expected=med,
                            score=round(z, 3),
                            severity=sev,
                            summary=_format_rate_summary(comp, "error_rate", err_rate, med, z, ws),
                        )
                    )

    return anomalies


def detect_new_templates(events: pd.DataFrame, baseline: Baseline) -> list[Anomaly]:
    """Detect NEW_TEMPLATE anomalies for template_ids not seen before train_end."""
    if events.empty or "template_id" not in events.columns:
        return []

    df = events.loc[events["template_id"].notna()].copy()
    if df.empty:
        return []

    df["_tpl_id"] = df["template_id"].astype(str)
    unseen = df.loc[~df["_tpl_id"].isin(baseline.known_templates)].copy()
    if unseen.empty:
        return []

    has_dataset_col = "dataset" in unseen.columns
    default_ds = str(unseen["dataset"].iloc[0]) if has_dataset_col else baseline.dataset
    freq = WINDOW_BY_DATASET.get(default_ds, "5min")
    unseen["_ws"] = pd.to_datetime(unseen["timestamp"], utc=True).dt.floor(freq)

    level_rank = {"FATAL": 4, "ERROR": 3, "WARNING": 2, "INFO": 1}
    anomalies: list[Anomaly] = []

    for (comp, tpl_id, ws_ts), grp in unseen.groupby(["component", "_tpl_id", "_ws"], sort=True):
        dataset = str(grp["dataset"].iloc[0]) if has_dataset_col else baseline.dataset
        ws = _to_utc_datetime(ws_ts)
        we = _window_end(ws, dataset)
        levels = [str(lvl).upper() for lvl in grp["level"].dropna()] if "level" in grp.columns else []
        is_err = any(lvl in ("ERROR", "FATAL") for lvl in levels)
        score = 6.0 if is_err else 4.0
        sev = score_to_severity(score)
        if sev is None:
            continue

        max_lvl = max(levels, key=lambda l: level_rank.get(l, 0)) if levels else "INFO"
        count = float(len(grp))
        anomalies.append(
            Anomaly(
                anomaly_id=make_anomaly_id(dataset, DetectorType.NEW_TEMPLATE, str(comp), ws),
                dataset=dataset,
                component=str(comp),
                detector=DetectorType.NEW_TEMPLATE,
                window_start=ws,
                window_end=we,
                metric_name="template",
                observed=count,
                expected=0.0,
                score=score,
                severity=sev,
                template_ids=[str(tpl_id)],
                summary=f"{comp} unseen template {tpl_id} ({int(count)}x, {max_lvl}) at {ws:%H:%M}",
            )
        )

    return anomalies


def detect_corrected_error_trend(
    metrics: pd.DataFrame,
    baseline: Baseline,
    min_windows: int = 3,
) -> list[Anomaly]:
    """Detect BGL CORRECTED_ERROR_TREND: corrected_error_count z >= 3.5 for >= min_windows consecutive windows."""
    if metrics.empty or "corrected_error_count" not in metrics.columns:
        return []

    has_dataset_col = "dataset" in metrics.columns
    if has_dataset_col:
        bgl_df = metrics.loc[metrics["dataset"] == "bgl"].copy()
    elif baseline.dataset == "bgl":
        bgl_df = metrics.copy()
    else:
        return []

    if bgl_df.empty:
        return []

    bgl_df["window_start"] = pd.to_datetime(bgl_df["window_start"], utc=True)
    bgl_df = bgl_df.sort_values(["component", "window_start"])
    step = pd.Timedelta(WINDOW_BY_DATASET["bgl"])
    anomalies: list[Anomaly] = []

    def _flush_run(comp_str: str, run: list[dict]) -> None:
        if len(run) < min_windows:
            return
        mean_z = float(sum(item["z"] for item in run) / len(run))
        sev = score_to_severity(mean_z)
        if sev is None:
            return
        start_ws = run[0]["ws"]
        end_we = run[-1]["we"]
        peak_val = max(item["val"] for item in run)
        mean_med = float(sum(item["med"] for item in run) / len(run))
        anomalies.append(
            Anomaly(
                anomaly_id=make_anomaly_id("bgl", DetectorType.CORRECTED_ERROR_TREND, comp_str, start_ws),
                dataset="bgl",
                component=comp_str,
                detector=DetectorType.CORRECTED_ERROR_TREND,
                window_start=start_ws,
                window_end=end_we,
                metric_name="corrected_error_count",
                observed=float(peak_val),
                expected=mean_med,
                score=round(mean_z, 3),
                severity=sev,
                summary=(
                    f"{comp_str} corrected_error_count elevated "
                    f"({int(run[0]['val'])}->{int(run[-1]['val'])}, peak {int(peak_val)}) "
                    f"over {len(run)} windows (mean z={mean_z:.1f}) at {start_ws:%H:%M}"
                ),
            )
        )

    for comp, comp_df in bgl_df.groupby("component", sort=False):
        comp_str = str(comp)
        current_run: list[dict] = []
        prev_ws: pd.Timestamp | None = None

        for row in comp_df.itertuples(index=False):
            ws_ts = pd.Timestamp(getattr(row, "window_start"))
            ws = _to_utc_datetime(ws_ts)
            we = _window_end(ws, "bgl")
            val = float(getattr(row, "corrected_error_count"))

            is_consecutive = prev_ws is not None and (ws_ts - prev_ws) <= step
            if not is_consecutive and current_run:
                _flush_run(comp_str, current_run)
                current_run = []

            if not math.isnan(val) and val >= 2.0:
                med, mad = expected(baseline, comp_str, "corrected_error_count", ws)
                z = _effective_z(val, med, mad, "corrected_error_count")
                if val > med and z >= SCORE_THRESHOLD:
                    current_run.append({"ws": ws, "we": we, "val": val, "med": med, "z": z})
                elif current_run:
                    _flush_run(comp_str, current_run)
                    current_run = []
            elif current_run:
                _flush_run(comp_str, current_run)
                current_run = []

            prev_ws = ws_ts

        if current_run:
            _flush_run(comp_str, current_run)

    return anomalies


def detect_latency_spikes(metrics: pd.DataFrame, baseline: Baseline) -> list[Anomaly]:
    """Detect OpenStack LATENCY_SPIKE anomalies (latency_p95_s, duration_p95_s, http_5xx_count)."""
    if metrics.empty:
        return []

    has_dataset_col = "dataset" in metrics.columns
    if has_dataset_col:
        os_df = metrics.loc[metrics["dataset"] == "openstack"]
    elif baseline.dataset == "openstack":
        os_df = metrics
    else:
        return []

    if os_df.empty:
        return []

    anomalies: list[Anomaly] = []

    for row in os_df.itertuples(index=False):
        comp = str(getattr(row, "component"))
        ws = _to_utc_datetime(getattr(row, "window_start"))
        we = _window_end(ws, "openstack")

        best: tuple[float, str, float, float, Severity] | None = None

        for metric in ("latency_p95_s", "duration_p95_s"):
            if not hasattr(row, metric):
                continue
            val = float(getattr(row, metric))
            if math.isnan(val) or val <= 0.0:
                continue
            med, mad = expected(baseline, comp, metric, ws)
            z = _effective_z(val, med, mad, metric)
            sev = score_to_severity(z)
            if sev is not None and (best is None or z > best[0]):
                best = (z, metric, val, med, sev)

        if hasattr(row, "http_5xx_count"):
            val_5xx = float(getattr(row, "http_5xx_count"))
            if not math.isnan(val_5xx) and val_5xx > 0.0:
                med, mad = expected(baseline, comp, "http_5xx_count", ws)
                if med == 0.0:
                    z = 3.5 + min(val_5xx, 10.0)
                else:
                    z = _effective_z(val_5xx, med, mad, "http_5xx_count")
                sev = score_to_severity(z)
                if sev is not None and (best is None or z > best[0]):
                    best = (z, "http_5xx_count", val_5xx, med, sev)

        if best is not None:
            z, metric, val, med, sev = best
            if metric == "http_5xx_count":
                summary = f"{comp} http_5xx_count {val:.0f} vs typical {med:.0f} (score={z:.1f}) at {ws:%H:%M}"
            else:
                summary = f"{comp} {metric} {val:.2f}s vs typical {med:.2f}s (z={z:.1f}) at {ws:%H:%M}"
            anomalies.append(
                Anomaly(
                    anomaly_id=make_anomaly_id("openstack", DetectorType.LATENCY_SPIKE, comp, ws),
                    dataset="openstack",
                    component=comp,
                    detector=DetectorType.LATENCY_SPIKE,
                    window_start=ws,
                    window_end=we,
                    metric_name=metric,
                    observed=val,
                    expected=med,
                    score=round(z, 3),
                    severity=sev,
                    summary=summary,
                )
            )

    return anomalies


def detect_sequence_surprise(
    events: pd.DataFrame,
    model: NGramModel,
    threshold: float,
) -> list[Anomaly]:
    """Detect SEQUENCE_SURPRISE anomalies where window template sequence surprise exceeds threshold."""
    if events.empty or "template_id" not in events.columns:
        return []

    df = events.loc[events["template_id"].notna()].copy()
    if df.empty:
        return []

    has_dataset_col = "dataset" in df.columns
    default_ds = str(df["dataset"].iloc[0]) if has_dataset_col else "bgl"
    freq = WINDOW_BY_DATASET.get(default_ds, "5min")

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp")
    df["window_start"] = df["timestamp"].dt.floor(freq)

    if default_ds == "openstack" and "instance_id" in df.columns:
        seq_key = df["instance_id"].where(
            df["instance_id"].notna() & (df["instance_id"].astype(str) != ""),
            df["component"],
        )
        df["seq_key"] = seq_key.fillna("UNKNOWN").astype(str)
    else:
        df["seq_key"] = df["component"].fillna("UNKNOWN").astype(str)

    eff_threshold = threshold if threshold > 0 else max(model.threshold, 1e-6)
    best_by_comp_win: dict[tuple[str, datetime], Anomaly] = {}

    grouped_seqs: dict[tuple[str, str, pd.Timestamp], list[str]] = {}
    for comp_val, sk_val, ws_val, tpl_val in zip(
        df["component"].astype(str),
        df["seq_key"],
        df["window_start"],
        df["template_id"].astype(str),
    ):
        gkey = (comp_val, sk_val, ws_val)
        bucket = grouped_seqs.get(gkey)
        if bucket is None:
            grouped_seqs[gkey] = [tpl_val]
        else:
            bucket.append(tpl_val)

    for (comp_str, _seq_key, ws_ts), seq in grouped_seqs.items():
        if len(seq) < 3:
            continue

        seq_slice = seq[-50:]
        s = model.surprise(seq_slice)
        if s <= eff_threshold:
            continue

        score = (s / eff_threshold) * 4.0
        sev = score_to_severity(score)
        if sev is None:
            continue

        dataset = default_ds
        ws = _to_utc_datetime(ws_ts)
        we = _window_end(ws, dataset)
        unique_tpls = list(dict.fromkeys(seq_slice))[:10]

        anom = Anomaly(
            anomaly_id=make_anomaly_id(dataset, DetectorType.SEQUENCE_SURPRISE, comp_str, ws),
            dataset=dataset,
            component=comp_str,
            detector=DetectorType.SEQUENCE_SURPRISE,
            window_start=ws,
            window_end=we,
            metric_name="sequence",
            observed=round(s, 4),
            expected=round(eff_threshold, 4),
            score=round(score, 3),
            severity=sev,
            template_ids=unique_tpls,
            summary=(
                f"{comp_str} sequence surprise {s:.2f} vs threshold {eff_threshold:.2f} "
                f"(score={score:.1f}) at {ws:%H:%M}"
            ),
        )

        key = (comp_str, ws)
        if key not in best_by_comp_win or anom.score > best_by_comp_win[key].score:
            best_by_comp_win[key] = anom

    return list(best_by_comp_win.values())
