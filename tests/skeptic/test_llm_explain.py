"""Phase 7 tests: LLMVerdictText, explain_with_llm, redaction, off-mode fallback, and top-20 quota cap."""
from __future__ import annotations

import sys
import types
import pytest

import logpulse.agents.skeptic.trial as trial_mod
from logpulse.agents.skeptic.agent import skeptic_review
from logpulse.agents.skeptic.checks import build_benign_templates
from logpulse.agents.skeptic.trial import (
    LLMVerdictText,
    TrialContext,
    explain_with_llm,
    put_on_trial,
)
from logpulse.contracts import EvidenceRef, Severity, Verdict

from . import fixtures as fx


@pytest.fixture(scope="module")
def toy_ctx() -> TrialContext:
    metrics = fx.make_toy_metrics()
    templates = fx.make_toy_templates()
    incidents_train = fx.make_toy_incidents()
    events_train = fx.make_toy_events()
    anomalies = fx.make_toy_anomalies()
    benign = set(build_benign_templates(events_train, templates, incidents_train, fx.LOOKBACK))
    return TrialContext(
        metrics=metrics,
        templates=templates,
        incidents_train=incidents_train,
        all_anomalies=anomalies,
        benign_templates=benign,
        lookback_minutes=fx.LOOKBACK,
        train_end=fx.toy_train_end(),
        events_train=events_train,
    )


def test_explain_with_llm_off_mode_never_calls_provider(monkeypatch, toy_ctx):
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "off")
    called = False

    def boom(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("complete_json must not be called when LOGPULSE_LLM_MODE=off")

    monkeypatch.setattr(trial_mod, "_resolve_complete_json", lambda: boom)

    anom = fx.toy_anomalies_by_role()["real_spike"]
    det_trial = put_on_trial(anom, toy_ctx)
    out = explain_with_llm(det_trial, anom)
    assert out == det_trial
    assert out.llm_used is False
    assert called is False


def test_explain_with_llm_handles_none_and_provider_exceptions(monkeypatch, toy_ctx):
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "live")
    anom = fx.toy_anomalies_by_role()["real_spike"]
    det_trial = put_on_trial(anom, toy_ctx)

    # Provider returns None (e.g. missing API key / rate limit / cache miss in recorded mode)
    monkeypatch.setattr(trial_mod, "_resolve_complete_json", lambda: (lambda *a, **kw: None))
    assert explain_with_llm(det_trial, anom) == det_trial

    # Provider raises unexpected error -> clean fallback
    def fail(*a, **kw):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(trial_mod, "_resolve_complete_json", lambda: fail)
    assert explain_with_llm(det_trial, anom) == det_trial


def test_explain_with_llm_rewrites_wording_preserves_verdict_and_sanitizes_citations(
    monkeypatch, toy_ctx
):
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "live")
    anom = fx.toy_anomalies_by_role()["real_spike"]
    det_trial = put_on_trial(anom, toy_ctx)
    first_eid = anom.evidence[0].event_id  # "bgl:900001"

    def fake_complete_json(prompt: str, schema: type, system: str | None = None):
        assert schema is LLMVerdictText
        assert system and "Do NOT contradict" in system
        return LLMVerdictText(
            rationale=(
                f"Sustained kernel TLB errors on R00 match two historical outages "
                f"[{first_eid}] [bgl:999999_hallucinated]."
            ),
            prosecution=["Not a daily cron", "100% historical failure rate", "4-window run", "Extra 4th bullet"],
            defense=["Isolated to R00 so far", "Extra 2", "Extra 3", "Extra 4"],
        )

    # Test via sys.modules["logpulse.llm.client"] just like post-merge integration with P4
    fake_client_mod = types.ModuleType("logpulse.llm.client")
    fake_client_mod.complete_json = fake_complete_json  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "logpulse.llm.client", fake_client_mod)

    out = explain_with_llm(det_trial, anom)
    assert out.llm_used is True
    # Verdict, score, confidence, checks, and evidence MUST remain completely untouched
    assert out.verdict == det_trial.verdict == Verdict.CONFIRMED
    assert out.real_score == det_trial.real_score
    assert out.confidence == det_trial.confidence
    assert out.checks == det_trial.checks
    assert out.evidence == det_trial.evidence

    # Hallucinated citation removed, valid citation retained, bullets capped at <= 3
    assert f"[{first_eid}]" in out.rationale
    assert "999999_hallucinated" not in out.rationale
    assert len(out.prosecution) == 3
    assert len(out.defense) == 3


def test_explain_with_llm_redacts_snippets_and_caps_evidence_at_five(monkeypatch, toy_ctx):
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "live")
    base_anom = fx.toy_anomalies_by_role()["real_spike"]

    # Attach 7 evidence refs containing sensitive IPv4, request_id, UUID, and Bearer token
    sensitive_snippet = (
        "Socket to 172.16.96.116 failed for req-3ea4052c-fe1a-409b-b8cc-1e88b294cd1d "
        "instance b9000564-fe1a-409b-b8cc-1e88b294cd1d auth Bearer SuperSecretToken99"
    )
    eight_refs = [
        EvidenceRef(
            event_id=f"bgl:{950000 + i}",
            timestamp=base_anom.window_start,
            component="R00",
            template_id="bgl_T12",
            level="FATAL",
            snippet=sensitive_snippet,
        )
        for i in range(7)
    ]
    anom = base_anom.model_copy(
        update={
            "summary": "Error burst from 10.20.30.40 on R00",
            "evidence": eight_refs,
        }
    )
    det_trial = put_on_trial(anom, toy_ctx)

    captured_prompts: list[str] = []

    def inspect_prompt(prompt: str, schema: type, system: str | None = None):
        captured_prompts.append(prompt)
        return LLMVerdictText(
            rationale="Kernel errors persisted across four windows on R00.",  # no citation -> auto-appended
            prosecution=["Sustained error burst"],
            defense=["Single rack affected"],
        )

    monkeypatch.setattr(trial_mod, "_resolve_complete_json", lambda: inspect_prompt)
    out = explain_with_llm(det_trial, anom)

    assert len(captured_prompts) == 1
    prompt = captured_prompts[0]

    # Sensitive values redacted before reaching complete_json
    assert "172.16.96.116" not in prompt and "<IP>" in prompt
    assert "10.20.30.40" not in prompt
    assert "req-3ea4052c-fe1a-409b-b8cc-1e88b294cd1d" not in prompt and "<REQ>" in prompt
    assert "b9000564-fe1a-409b-b8cc-1e88b294cd1d" not in prompt and "<UUID>" in prompt
    assert "SuperSecretToken99" not in prompt and "<SECRET>" in prompt

    # At most 5 EvidenceRef items included in prompt
    for i in range(5):
        assert f"[bgl:{950000 + i}]" in prompt
    assert "[bgl:950005]" not in prompt
    assert "[bgl:950006]" not in prompt

    # Auto-attached valid citation because LLM omitted brackets
    assert "[bgl:950000]" in out.rationale
    assert out.llm_used is True


def test_skeptic_review_skips_dismissed_and_caps_llm_calls_at_top_20_by_severity(
    monkeypatch, toy_ctx
):
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "live")
    roles = fx.toy_anomalies_by_role()

    # Build 26 anomalies:
    # - 1 DISMISSED (daily_spike, HIGH)
    # - 12 CRITICAL real_spikes
    # - 10 HIGH real_spikes (lower score)
    # - 3 MEDIUM blips (NEEDS_MORE_EVIDENCE)
    # Total eligible (CONFIRMED + NEEDS_MORE_EVIDENCE) = 25 -> only top 20 (12 CRITICAL + 8 HIGH) get LLM!
    batch = [roles["daily_spike"]]
    for i in range(12):
        batch.append(
            roles["real_spike"].model_copy(
                update={
                    "anomaly_id": f"bgl:crit:{i:02d}",
                    "severity": Severity.CRITICAL,
                    "score": 10.0 + i,
                }
            )
        )
    for i in range(10):
        batch.append(
            roles["real_spike"].model_copy(
                update={
                    "anomaly_id": f"bgl:high:{i:02d}",
                    "severity": Severity.HIGH,
                    "score": 5.0 + i * 0.2,
                }
            )
        )
    for i in range(3):
        batch.append(
            roles["blip"].model_copy(
                update={
                    "anomaly_id": f"bgl:med_blip:{i:02d}",
                    "severity": Severity.MEDIUM,
                    "score": 4.0 + i * 0.1,
                }
            )
        )

    monkeypatch.setattr(
        trial_mod,
        "_resolve_complete_json",
        lambda: (
            lambda prompt, schema, system=None: LLMVerdictText(
                rationale="Rewritten rationale [bgl:900001].",
                prosecution=["Pro"],
                defense=["Def"],
            )
        ),
    )

    # Use isolated context per test so anomalies don't cross-corroborate daily_spike
    isolated_ctx = TrialContext(
        metrics=toy_ctx.metrics,
        templates=toy_ctx.templates,
        incidents_train=toy_ctx.incidents_train,
        all_anomalies=[],  # keep corroboration False so verdicts stay deterministic
        benign_templates=toy_ctx.benign_templates,
        lookback_minutes=toy_ctx.lookback_minutes,
        train_end=toy_ctx.train_end,
        events_train=toy_ctx.events_train,
    )
    trials = skeptic_review(batch, "bgl", "sample", use_llm=True, ctx=isolated_ctx)
    by_id = {t.anomaly_id: t for t in trials}

    # 1. DISMISSED never invokes LLM
    assert by_id[roles["daily_spike"].anomaly_id].verdict == Verdict.DISMISSED
    assert by_id[roles["daily_spike"].anomaly_id].llm_used is False

    # 2. Exactly 20 trials used LLM: all 12 CRITICAL + top 8 HIGH (scores 5.4..6.8), 0 MEDIUM
    llm_ids = {t.anomaly_id for t in trials if t.llm_used}
    assert len(llm_ids) == 20
    assert all(f"bgl:crit:{i:02d}" in llm_ids for i in range(12))
    assert sum(1 for i in range(10) if f"bgl:high:{i:02d}" in llm_ids) == 8
    assert f"bgl:high:00" not in llm_ids and f"bgl:high:01" not in llm_ids
    assert all(f"bgl:med_blip:{i:02d}" not in llm_ids for i in range(3))
