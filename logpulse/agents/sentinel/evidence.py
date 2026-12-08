"""Evidence attachment for Sentinel anomalies."""
from __future__ import annotations

import pandas as pd

from logpulse.contracts import Anomaly, DetectorType
from logpulse.data import store

_LEVEL_PRIORITY = {
    "FATAL": 4,
    "ERROR": 3,
    "WARNING": 2,
    "INFO": 1,
}


def _to_utc_ts(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def attach_evidence(anomaly: Anomaly, events: pd.DataFrame, k: int = 5) -> Anomaly:
    """Attach up to ``k`` most relevant ``EvidenceRef`` lines to ``anomaly``."""
    if events.empty or k <= 0:
        return anomaly.model_copy(update={"evidence": []})

    ws = _to_utc_ts(anomaly.window_start)
    we = _to_utc_ts(anomaly.window_end)

    comp_mask = events["component"].astype(str) == anomaly.component
    if not comp_mask.any():
        return anomaly.model_copy(update={"evidence": []})

    ts = pd.to_datetime(events["timestamp"], utc=True)
    if ws == we:
        window_mask = comp_mask & (ts == ws)
    else:
        window_mask = comp_mask & (ts >= ws) & (ts < we)

    if not window_mask.any() and ws != we:
        window_mask = comp_mask & (ts >= ws) & (ts <= we)

    if not window_mask.any():
        return anomaly.model_copy(update={"evidence": []})

    candidates = events.loc[window_mask].copy()

    candidates["_ts"] = pd.to_datetime(candidates["timestamp"], utc=True)
    candidates["_level_rank"] = (
        candidates["level"].astype(str).str.upper().map(_LEVEL_PRIORITY).fillna(0).astype(int)
        if "level" in candidates.columns
        else 0
    )

    preferred_templates = set(anomaly.template_ids or [])
    if preferred_templates and "template_id" in candidates.columns:
        candidates["_tpl_match"] = candidates["template_id"].astype(str).isin(preferred_templates).astype(int)
    else:
        candidates["_tpl_match"] = 0

    if anomaly.detector == DetectorType.CORRECTED_ERROR_TREND and "message" in candidates.columns:
        msgs = candidates["message"].fillna("").astype(str)
        candidates["_signal_match"] = (
            msgs.str.contains("corrected", case=False, regex=False)
            | msgs.str.startswith("CE sym")
        ).astype(int)
    else:
        candidates["_signal_match"] = 0

    sort_cols = ["_tpl_match", "_signal_match", "_level_rank", "_ts"]
    if not preferred_templates:
        sort_cols = ["_level_rank", "_signal_match", "_tpl_match", "_ts"]

    ranked = candidates.sort_values(by=sort_cols, ascending=False)
    evidence_refs = store.to_evidence(ranked, max_items=k)
    return anomaly.model_copy(update={"evidence": evidence_refs})
