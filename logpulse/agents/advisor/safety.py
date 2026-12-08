"""Recommendation checks adapted from RecoverIT's remediation/policies.py."""
import re

from logpulse.contracts import Recommendation
from logpulse.llm.redact import redact_evidence

COMMAND_SYNTAX_PATTERNS = [
    re.compile(pattern, re.IGNORECASE) for pattern in (
        r"\b(?:kubectl|docker|systemctl)\s+[\w-]+",
        r"\bsudo\s+\S+",
        r"\brm\s+-[rf]+",
        r"\b(?:curl|wget)\b[^\r\n|]*\|\s*(?:ba|z)?sh\b",
        r"\b(?:drop|truncate)\s+table\b",
        r"(?:^|\n)\s*(?:[$>]\s+|\x60{3}(?:sh|bash|shell|powershell)\b)",
    )
]
SECRET_PATTERNS = [
    re.compile(pattern, re.IGNORECASE) for pattern in (
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        r"""\b(?:password|passwd|pwd|secret|token|(?:api|private|access)[_-]?key)["']?\s*[:=]\s*(?!\s|["']?<SECRET>)\S+""",
        r"\bbearer\s+[A-Za-z0-9._~+/=-]+",
        r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
        r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b",
        r"\b[A-Za-z][A-Za-z0-9+.-]*://[^/\s:@]+:[^/\s@]+@",
    )
]


def sanitize_recommendation(rec: Recommendation, min_confidence: float = 0.5) -> Recommendation:
    if not 0 <= min_confidence <= 1:
        raise ValueError("Expected min_confidence between zero and one")
    text = "\n".join([
        rec.title, *rec.steps, rec.rationale, rec.expected_impact, rec.blocked_reason or "",
    ])
    evidence = [
        ref for ref in redact_evidence(rec.evidence)
        if ref.event_id.strip() and not any(pattern.search(ref.snippet) for pattern in SECRET_PATTERNS)
    ]
    if any(pattern.search(text) for pattern in SECRET_PATTERNS):
        reason = "Recommendation contained a possible credential."
    elif any(pattern.search(text) for pattern in COMMAND_SYNTAX_PATTERNS):
        reason = "Recommendation contained executable command syntax."
    elif rec.confidence < min_confidence or not evidence:
        reason = "Recommendation needs stronger evidence or confidence."
    elif rec.blocked:
        reason = "Recommendation was marked as blocked."
    else:
        return rec.model_copy(update={"requires_human_approval": True, "evidence": evidence})

    return rec.model_copy(update={
        "title": "Escalate to on-call", "steps": ["Escalate to the on-call engineer for manual review."],
        "rationale": reason, "expected_impact": "Manual review before any change.",
        "expected_recovery_minutes": None, "requires_human_approval": True,
        "blocked": True, "blocked_reason": reason, "evidence": evidence,
    })
