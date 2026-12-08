"""Phase 5 tests: scoring engine, TrialContext, put_on_trial, and contract serialization."""
from __future__ import annotations

import json
import pandas as pd
import pytest

from logpulse.agents.skeptic.checks import build_benign_templates, load_benign_templates
from logpulse.agents.skeptic.scoring import DEFAULT_WEIGHTS_PATH, load_weights, score_checks
from logpulse.agents.skeptic.trial import TrialContext, build_trial_context, put_on_trial
from logpulse.contracts import (
    INCIDENT_COLUMNS,
    LEAKY_COLUMNS,
    CheckResult,
    Severity,
    TrialResult,
    Verdict,
)
from logpulse.io import load_models, save_json, save_models

from . import fixtures as fx


@pytest.fixture(scope="module")
def toy_ctx() -> TrialContext:
    metrics = fx.make_toy_metrics()
    templates = fx.make_toy_templates()
    incidents_train = fx.make_toy_incidents()
    events_train = fx.make_toy_events()
    anomalies = fx.make_toy_anomalies()
    benign = set(build_benign_templates(events_train, templates, incidents_train, fx.LOOKBACK))
    # Construct with the exact 6 positional fields from the architecture contract
    return TrialContext(
        metrics,
        templates,
        incidents_train,
        anomalies,
        benign,
        fx.LOOKBACK,
    )


# ------------------------------------------------------------------ scoring.py

def test_load_weights_default_file():
    assert DEFAULT_WEIGHTS_PATH.exists()
    cfg = load_weights()
    assert pytest.approx(sum(cfg["weights"].values())) == 1.0
    assert cfg["weights"] == {
        "seasonality": 0.20,
        "historical_precedent": 0.30,
        "persistence": 0.20,
        "corroboration": 0.15,
        "known_benign": 0.15,
    }
    assert cfg["thresholds"] == {"confirmed": 0.60, "dismissed": 0.35}
    assert cfg["severity_bonus"] == {
        "CRITICAL": 0.10,
        "HIGH": 0.05,
        "MEDIUM": 0.0,
        "LOW": 0.0,
    }


def test_load_weights_errors_on_missing_or_inverted_thresholds(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_weights(tmp_path / "nope.json")

    bad = tmp_path / "bad_weights.json"
    bad.write_text(json.dumps({"thresholds": {"confirmed": 0.30, "dismissed": 0.50}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_weights(bad)


def test_score_checks_boundaries_and_confidence():
    def mk(w_true: float, w_false: float) -> list[CheckResult]:
        items = []
        if w_true > 0:
            items.append(CheckResult(name="seasonality", points_to_real=True, weight=w_true, detail="pro"))
        if w_false > 0:
            items.append(CheckResult(name="persistence", points_to_real=False, weight=w_false, detail="def"))
        return items

    # Exact confirmed threshold (0.60) -> CONFIRMED, confidence 0.0
    score, verdict, conf = score_checks(mk(0.60, 0.40), Severity.LOW)
    assert score == 0.60 and verdict == Verdict.CONFIRMED and conf == 0.0

    # Max confirmed (1.0 with CRITICAL clamping) -> CONFIRMED, confidence 1.0
    score, verdict, conf = score_checks(mk(1.0, 0.0), Severity.CRITICAL)
    assert score == 1.0 and verdict == Verdict.CONFIRMED and conf == 1.0

    # Exact dismissed threshold (0.35) -> DISMISSED, confidence 0.0
    score, verdict, conf = score_checks(mk(0.35, 0.65), Severity.LOW)
    assert score == 0.35 and verdict == Verdict.DISMISSED and conf == 0.0

    # Min dismissed (0.0) -> DISMISSED, confidence 1.0
    score, verdict, conf = score_checks(mk(0.0, 1.0), Severity.LOW)
    assert score == 0.0 and verdict == Verdict.DISMISSED and conf == 1.0

    # Midpoint of undecided band (0.475) -> NEEDS_MORE_EVIDENCE, confidence 1.0
    score, verdict, conf = score_checks(mk(0.475, 0.525), Severity.MEDIUM)
    assert score == 0.475 and verdict == Verdict.NEEDS_MORE_EVIDENCE and conf == 1.0


def test_score_checks_severity_bonus_and_empty_checks():
    chks = [
        CheckResult(name="seasonality", points_to_real=True, weight=0.55, detail="pro"),
        CheckResult(name="persistence", points_to_real=False, weight=0.45, detail="def"),
    ]
    # MEDIUM (0.0 bonus) -> 0.55 -> NEEDS_MORE_EVIDENCE
    s_med, v_med, _ = score_checks(chks, Severity.MEDIUM)
    assert s_med == 0.55 and v_med == Verdict.NEEDS_MORE_EVIDENCE

    # HIGH (+0.05 bonus) -> 0.60 -> CONFIRMED
    s_high, v_high, _ = score_checks(chks, Severity.HIGH)
    assert s_high == 0.60 and v_high == Verdict.CONFIRMED

    # Empty checks -> safe inconclusive fallback
    assert score_checks([], Severity.LOW) == (0.5, Verdict.NEEDS_MORE_EVIDENCE, 0.0)


def test_score_checks_weight_overrides_and_novel_precedent_halving():
    chks = [
        CheckResult(name="seasonality", points_to_real=False, weight=0.20, detail="daily"),
        CheckResult(
            name="historical_precedent",
            points_to_real=True,
            weight=0.15,
            value=None,
            detail="No similar spike → never seen before, treated as real",
        ),
    ]
    # Flat override dict: seasonality=0.20, historical_precedent=0.40 (halved to 0.20 -> 0.20 / 0.40 = 0.50)
    score, verdict, _ = score_checks(
        chks,
        Severity.LOW,
        weights={"seasonality": 0.20, "historical_precedent": 0.40},
    )
    assert score == 0.50 and verdict == Verdict.NEEDS_MORE_EVIDENCE


# -------------------------------------------------------------------- trial.py

def test_put_on_trial_toy_verdicts(toy_ctx):
    roles = fx.toy_anomalies_by_role()

    t_real = put_on_trial(roles["real_spike"], toy_ctx)
    assert t_real.verdict == Verdict.CONFIRMED
    assert t_real.real_score == pytest.approx(0.95)
    assert t_real.confidence == pytest.approx(0.875)
    assert len(t_real.checks) == 5
    assert len(t_real.prosecution) == 4 and len(t_real.defense) == 1
    assert t_real.rationale.startswith("CONFIRMED (0.95):")
    assert "Defense:" in t_real.rationale
    assert t_real.evidence == roles["real_spike"].evidence
    assert t_real.llm_used is False

    t_daily = put_on_trial(roles["daily_spike"], toy_ctx)
    assert t_daily.verdict == Verdict.DISMISSED
    assert t_daily.real_score == pytest.approx(0.25)
    assert t_daily.confidence == pytest.approx((0.35 - 0.25) / 0.35, abs=1e-4)
    assert len(t_daily.prosecution) == 1 and len(t_daily.defense) == 4
    assert t_daily.rationale.startswith("DISMISSED (0.25):")
    assert "Prosecution:" in t_daily.rationale

    t_blip = put_on_trial(roles["blip"], toy_ctx)
    assert t_blip.verdict == Verdict.NEEDS_MORE_EVIDENCE
    assert t_blip.real_score == pytest.approx(0.50 / 0.85, abs=1e-4)
    assert len(t_blip.prosecution) == 3 and len(t_blip.defense) == 2
    assert t_blip.rationale.startswith("NEEDS_MORE_EVIDENCE (0.59):")


def test_trial_results_pass_io_contract_round_trip(tmp_path, toy_ctx):
    """Architecture §12 contract check: outputs save and reload cleanly with load_models."""
    trials = [put_on_trial(a, toy_ctx) for a in fx.make_toy_anomalies()]
    out_file = tmp_path / "trials.json"
    save_models(out_file, trials)
    reloaded = load_models(out_file, TrialResult)
    assert reloaded == trials


def test_build_trial_context_enforces_split_strips_leaky_and_writes_benign_json(
    tmp_path, monkeypatch
):
    """Verify build_trial_context against on-disk Parquet + split.json (with injected test incidents)."""
    import logpulse.config as cfg_mod
    import logpulse.agents.skeptic.trial as trial_mod

    proc_root = tmp_path / "processed"
    out_root = tmp_path / "outputs"
    monkeypatch.setattr(cfg_mod, "PROCESSED_DIR", proc_root)
    monkeypatch.setattr(cfg_mod, "OUTPUT_DIR", out_root)
    monkeypatch.setattr(trial_mod, "_try_store", lambda: None)

    ds_dir = proc_root / "sample" / "bgl"
    ds_dir.mkdir(parents=True)

    fx.make_toy_metrics().to_parquet(ds_dir / "metrics.parquet", index=False)
    fx.make_toy_templates().to_parquet(ds_dir / "templates.parquet", index=False)

    # Inject a test-period event and a test-period incident to confirm both are filtered out!
    ev = fx.make_toy_events()
    test_ev = ev.iloc[[0]].copy()
    test_ev["timestamp"] = fx.at(6, "15:00")
    test_ev["event_id"] = "bgl:999999"
    pd.concat([ev, test_ev], ignore_index=True).to_parquet(ds_dir / "events.parquet", index=False)

    inc = fx.make_toy_incidents()
    future_inc = pd.DataFrame(
        [{
            "incident_id": "gt:bgl:test_leak",
            "dataset": "bgl",
            "component": "R01",
            "start_ts": fx.at(6, "02:10"),
            "end_ts": fx.at(6, "02:30"),
            "alert_count": 20,
            "alert_types": ["APPREAD"],
            "first_event_id": "bgl:999999",
        }],
        columns=INCIDENT_COLUMNS,
    )
    pd.concat([inc, future_inc], ignore_index=True).to_parquet(ds_dir / "incidents.parquet", index=False)
    save_json(ds_dir / "split.json", fx.make_toy_split())

    anomalies = fx.make_toy_anomalies()
    ctx = build_trial_context("bgl", "sample", anomalies)

    # 1. No leaky columns remain in metrics or events_train
    for col in LEAKY_COLUMNS:
        assert col not in ctx.metrics.columns
        assert col not in ctx.events_train.columns
    assert "alert_count" not in ctx.incidents_train.columns

    # 2. Strictly train-period incidents and events only
    assert "gt:bgl:test_leak" not in set(ctx.incidents_train["incident_id"])
    assert (ctx.incidents_train["start_ts"] < ctx.train_end).all()
    assert (ctx.events_train["timestamp"] < ctx.train_end).all()

    # 3. benign_templates.json written to outputs/sample/bgl/benign_templates.json
    benign_file = out_root / "sample" / "bgl" / "benign_templates.json"
    assert benign_file.exists()
    assert ctx.benign_templates == {"bgl_T3"}
    assert load_benign_templates(benign_file) == {"bgl_T3"}

    # 4. Trials run identically from built context
    verdicts = {a.component + ":" + a.metric_name: put_on_trial(a, ctx).verdict for a in anomalies}
    assert verdicts == {
        "R00:error_rate": Verdict.CONFIRMED,
        "R01:event_count": Verdict.DISMISSED,
        "R01:warning_count": Verdict.NEEDS_MORE_EVIDENCE,
    }
