"""Deterministic weighted scoring for Skeptic trials (Person 3).

Ported in spirit from RecoverIT's ``reasoning/ranking/ranking_engine.py`` +
``default_weights.json`` (pandeadwait/RecoverIT, branch ``remediation-integration``):
configurable positive support weights vs contradicting signals, clamped numeric score,
and threshold-derived categorical verdicts with calibrated confidence.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from logpulse.agents.skeptic.checks import NEVER_SEEN_WEIGHT_FACTOR
from logpulse.contracts import CheckResult, Severity, Verdict

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights.json"

FALLBACK_CONFIG: dict[str, dict[str, float]] = {
    "weights": {
        "seasonality": 0.20,
        "historical_precedent": 0.30,
        "persistence": 0.20,
        "corroboration": 0.15,
        "known_benign": 0.15,
    },
    "thresholds": {
        "confirmed": 0.60,
        "dismissed": 0.35,
    },
    "severity_bonus": {
        "CRITICAL": 0.10,
        "HIGH": 0.05,
        "MEDIUM": 0.0,
        "LOW": 0.0,
    },
}


def load_weights(path: Path | None = None) -> dict[str, Any]:
    """Load scoring configuration from ``weights.json`` (or a custom path)."""
    target = DEFAULT_WEIGHTS_PATH if path is None else Path(path)
    if not target.exists():
        if path is not None:
            raise FileNotFoundError(f"weights file not found: {target}")
        return json.loads(json.dumps(FALLBACK_CONFIG))
    data = json.loads(target.read_text(encoding="utf-8"))
    return _normalize_config(data)


def _normalize_config(raw: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Normalize either a full ``weights.json`` dict or a flat check-weight dict."""
    has_sections = any(k in raw for k in ("weights", "thresholds", "severity_bonus"))
    if has_sections:
        w_raw = raw.get("weights", FALLBACK_CONFIG["weights"])
        t_raw = {**FALLBACK_CONFIG["thresholds"], **raw.get("thresholds", {})}
        b_raw = {**FALLBACK_CONFIG["severity_bonus"], **raw.get("severity_bonus", {})}
    else:
        w_raw = raw
        t_raw = dict(FALLBACK_CONFIG["thresholds"])
        b_raw = dict(FALLBACK_CONFIG["severity_bonus"])

    confirmed = float(t_raw["confirmed"])
    dismissed = float(t_raw["dismissed"])
    if confirmed < dismissed:
        raise ValueError(
            f"confirmed threshold ({confirmed}) must be >= dismissed threshold ({dismissed})"
        )

    return {
        "weights": {str(k): float(v) for k, v in w_raw.items()},
        "thresholds": {"confirmed": confirmed, "dismissed": dismissed},
        "severity_bonus": {str(k): float(v) for k, v in b_raw.items()},
    }


def _effective_weight(
    check: CheckResult,
    weight_overrides: dict[str, float] | None,
) -> float:
    """Resolve the check's weight, preserving halved weight for novel precedents."""
    if weight_overrides is None or check.name not in weight_overrides:
        return max(0.0, float(check.weight))
    base = max(0.0, float(weight_overrides[check.name]))
    if check.name == "historical_precedent" and "never seen before" in check.detail.lower():
        return base * NEVER_SEEN_WEIGHT_FACTOR
    return base


def score_checks(
    checks: list[CheckResult],
    severity: Severity,
    weights: dict[str, Any] | None = None,
) -> tuple[float, Verdict, float]:
    """Combine check outcomes and severity into ``(real_score, verdict, confidence)``.

    Formula (architecture section 8.3):
        ``real_score = clip(Σ w * [points_to_real] / Σ w + severity_bonus, 0, 1)``
        ``verdict``: ``>= confirmed`` -> ``CONFIRMED``; ``<= dismissed`` -> ``DISMISSED``;
                     otherwise ``NEEDS_MORE_EVIDENCE``.
        ``confidence``: distance from the nearest decision threshold, scaled to ``0..1``.
    """
    if weights is None:
        cfg = load_weights()
        weight_overrides: dict[str, float] | None = None
    else:
        has_explicit_weights = "weights" in weights or not any(
            k in weights for k in ("thresholds", "severity_bonus")
        )
        cfg = _normalize_config(weights)
        weight_overrides = cfg["weights"] if has_explicit_weights else None

    confirmed_th = cfg["thresholds"]["confirmed"]
    dismissed_th = cfg["thresholds"]["dismissed"]
    sev_key = severity.value if isinstance(severity, Severity) else str(severity).upper()
    bonus = float(cfg["severity_bonus"].get(sev_key, 0.0))

    total_weight = 0.0
    real_weight = 0.0
    for chk in checks:
        w = _effective_weight(chk, weight_overrides)
        total_weight += w
        if chk.points_to_real:
            real_weight += w

    if total_weight <= 0.0:
        return 0.5, Verdict.NEEDS_MORE_EVIDENCE, 0.0

    raw_score = (real_weight / total_weight) + bonus
    real_score = round(min(1.0, max(0.0, raw_score)), 4)

    if real_score >= confirmed_th:
        verdict = Verdict.CONFIRMED
        span = max(1.0 - confirmed_th, 1e-9)
        confidence = (real_score - confirmed_th) / span
    elif real_score <= dismissed_th:
        verdict = Verdict.DISMISSED
        span = max(dismissed_th, 1e-9)
        confidence = (dismissed_th - real_score) / span
    else:
        verdict = Verdict.NEEDS_MORE_EVIDENCE
        half_gap = max((confirmed_th - dismissed_th) / 2.0, 1e-9)
        dist = min(real_score - dismissed_th, confirmed_th - real_score)
        confidence = dist / half_gap

    confidence = round(min(1.0, max(0.0, confidence)), 4)
    return real_score, verdict, confidence
