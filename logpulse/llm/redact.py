"""Log redaction patterns adapted from RecoverIT's evidence/security/redaction.py."""
from __future__ import annotations

import re

from logpulse.contracts import EvidenceRef

_UUID_BODY = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
_REQUEST_ID = re.compile(rf"\breq-{_UUID_BODY}\b", re.IGNORECASE)
_UUID = re.compile(rf"\b{_UUID_BODY}\b", re.IGNORECASE)
_HEX_ID = re.compile(r"(?<![\w])[\da-f]{32}(?![\w])", re.IGNORECASE | re.ASCII)
_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)"
_IPV4 = re.compile(rf"(?<![\w.]){_OCTET}(?:\.{_OCTET}){{3}}(?!\w|\.\d)", re.ASCII)
_BEARER = re.compile(r"\bbearer([ \t]+)[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b")
_AWS_ACCESS_KEY = re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")
_SECRET_ASSIGNMENT = re.compile(
    r"""(\b(?:password|passwd|pwd|api[_-]?key|client[_-]?secret|"""
    r"""(?:access|refresh)[_-]?token|aws[_-]?(?:secret[_-]?)?access[_-]?key)["']?[ \t]*[:=][ \t]*)"""
    r"""("(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*'|[^\s,;}\]"']+)""",
    re.IGNORECASE,
)


def _mask_assignment(match: re.Match[str]) -> str:
    quote = match[2][0] if match[2][0] in "\"'" else ""
    return f"{match[1]}{quote}<SECRET>{quote}"


def redact_text(text: str) -> str:
    """Mask credentials and common log identifiers, leaving diagnostic text intact."""
    text = _BEARER.sub(r"Bearer\1<SECRET>", text)
    text = _SECRET_ASSIGNMENT.sub(_mask_assignment, text)
    text = _JWT.sub("<SECRET>", text)
    text = _AWS_ACCESS_KEY.sub("<SECRET>", text)
    text = _REQUEST_ID.sub("<REQ>", text)
    text = _UUID.sub("<UUID>", text)
    text = _HEX_ID.sub("<ID>", text)
    return _IPV4.sub("<IP>", text)


def redact_evidence(refs: list[EvidenceRef]) -> list[EvidenceRef]:
    """Return evidence copies with redacted snippets and unchanged citation IDs."""
    limit = 240
    return [ref.model_copy(update={"snippet": redact_text(ref.snippet)[:limit]}) for ref in refs]
