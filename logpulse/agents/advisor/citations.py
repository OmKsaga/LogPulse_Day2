"""Validate answer citations using RecoverIT's evidence-reference approach."""
import re

CITATION_RE = r"\[((?:bgl|openstack):[^\]\r\n]+)\]"
_CITATION = re.compile(CITATION_RE)
_POSTFIX = re.compile(r"([.!?])((?:[ \t]+" + CITATION_RE + r")+)")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
_ABSTENTION = re.compile(
    r"(?:I (?:do not|don't) have enough evidence(?: to answer)?|"
    r"There is insufficient evidence(?: to answer)?)[.!]?",
    re.IGNORECASE,
)


def extract_citations(text: str) -> list[str]:
    return list(dict.fromkeys(_CITATION.findall(text)))


def validate_answer(answer_text: str, known_event_ids: set[str]) -> tuple[str, list[str], int]:
    """Retain cited statements and explicit abstentions. IDs must match supplied evidence."""
    kept = []
    cited = []
    removed = 0
    normalized = _POSTFIX.sub(lambda match: f"{match[2]}{match[1]}", answer_text.strip())
    for sentence in _SENTENCE_BREAK.split(normalized):
        sentence = sentence.strip()
        if not sentence:
            continue
        valid = [event_id for event_id in extract_citations(sentence) if event_id in known_event_ids]
        clean = _CITATION.sub(
            lambda match: match[0] if match[1] in known_event_ids else "", sentence
        ).strip()
        if (valid and _CITATION.sub("", clean).strip(" .!?")) or _ABSTENTION.fullmatch(clean):
            kept.append(clean)
            cited.extend(valid)
        else:
            removed += 1
    return "\n".join(kept), list(dict.fromkeys(cited)), removed
