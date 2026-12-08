"""Shared configuration. Do not edit on a person branch; ask Person 4."""
from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("LOGPULSE_DATA_DIR", ROOT_DIR / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = Path(os.environ.get("LOGPULSE_OUTPUT_DIR", ROOT_DIR / "outputs"))

DATASETS = ("bgl", "openstack")
SOURCES = ("sample", "full")          # sample = contiguous slice: BGL week 2005-11-21..28 + openstack_abnormal.log
DEFAULT_SOURCE = os.environ.get("LOGPULSE_SOURCE", "sample")

# Metric window per dataset (pandas offset alias)
WINDOW_BY_DATASET = {"bgl": "5min", "openstack": "1min"}

# BGL incident grouping: alert lines on the same rack less than this apart are one incident
INCIDENT_GAP = {"bgl": "10min", "openstack": "5min"}

# Look-back used for early warnings and failure patterns
LOOKBACK_MINUTES = {"bgl": 60, "openstack": 10}

# Fraction of the time range used for training (time-based split)
TRAIN_FRACTION = 0.6

# LLM
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
LLM_MODE = os.environ.get("LOGPULSE_LLM_MODE", "live")   # live | recorded | off
LLM_CACHE_DIR = OUTPUT_DIR / "llm_cache"

# Skeptic retry: how many times the router may send an anomaly back to Sentinel
MAX_EVIDENCE_RETRIES = 1


def processed_path(dataset: str, source: str, name: str) -> Path:
    """data/processed/{source}/{dataset}/{name}  e.g. processed_path('bgl','sample','events.parquet')"""
    return PROCESSED_DIR / source / dataset / name


def output_path(dataset: str, source: str, name: str) -> Path:
    """outputs/{source}/{dataset}/{name}  e.g. output_path('bgl','full','anomalies.json')"""
    return OUTPUT_DIR / source / dataset / name


# Day 2
PREDICTION_HORIZON_MINUTES = {"bgl": 60, "openstack": 10}   # a prediction "hits" if an incident starts within this
RISK_THRESHOLDS = {"HIGH": 0.66, "MEDIUM": 0.33}           # risk_score -> RiskLevel
TTF_ALPHA = 0.1                                              # conformal miscoverage: 90% ranges
REPLAY_STEP = {"bgl": "5min", "openstack": "1min"}
API_URL = os.environ.get("LOGPULSE_API_URL", "http://127.0.0.1:8000")


def risk_level_for(score: float) -> "RiskLevel":
    from logpulse.contracts import RiskLevel
    if score >= RISK_THRESHOLDS["HIGH"]:
        return RiskLevel.HIGH
    return RiskLevel.MEDIUM if score >= RISK_THRESHOLDS["MEDIUM"] else RiskLevel.LOW
