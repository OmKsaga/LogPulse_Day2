"""Log-level normalisation shared by the BGL and OpenStack parsers (Person 1)."""
from __future__ import annotations

LEVELS = ("INFO", "WARNING", "ERROR", "FATAL")

LEVEL_MAP = {
    "DEBUG": "INFO",
    "INFO": "INFO",
    "WARNING": "WARNING",
    "WARN": "WARNING",
    "ERROR": "ERROR",
    "SEVERE": "ERROR",
    "FATAL": "FATAL",
    "FAILURE": "FATAL",
    "CRITICAL": "FATAL",
}
DEFAULT_LEVEL = "INFO"


def normalize_level(raw_level: str) -> str:
    """Map any raw level to INFO / WARNING / ERROR / FATAL (unknown → INFO)."""
    return LEVEL_MAP.get(raw_level.upper(), DEFAULT_LEVEL)
