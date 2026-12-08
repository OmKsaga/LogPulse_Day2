# LogPulse — Architecture

> **Predictive Incident Intelligence** for the Bosch hackathon.
> *We don't just detect failures. We forecast them, put every alert on trial before it reaches a human, and prove it by replaying a real outage and calling it minutes early.*

This document is the **single source of truth for integration**. Every name, file path, function signature and data shape below is fixed. Four people build on four branches (`person1` … `person4`) and the branches are merged into `integration` at the end of each day. If you need to change anything in this file, raise it with Person 4 (the integration owner) first. Never change a shared contract silently.

---

## 1. System overview

```
             ┌──────────────────────────────── DATA LAYER (Person 1, plain code) ───────────────────────────────┐
 raw logs ──►│ parsers (BGL, OpenStack) → template mining → events.parquet → metrics.parquet → incidents.parquet │
             └──────────────────────────────────────────────┬──────────────────────────────────────────────────┘
                                                            │  logpulse.data.store  (read API = agent tools)
                                                            ▼
   ┌──────────────┐   anomalies   ┌──────────────┐  trials   ┌────────────────────┐
   │   SENTINEL   │──────────────►│   SKEPTIC    │──────────►│ ADVISOR (router)   │
   │ detect       │◄──────────────│ put on trial │           │ route_after_skeptic│
   │ (Person 2)   │ widen window  │ (Person 3)   │           │ (Person 4)         │
   └──────────────┘ if NEEDS_MORE └──────────────┘           └─────────┬──────────┘
                    _EVIDENCE                                          │ confirmed anomalies
                                                                       ▼
                                               ┌────────────────────────────────────────┐
                                               │ ORACLE                                  │
                                               │  correlation graph + root cause (P3)    │
                                               │  failure patterns + time-to-failure (P2)│
                                               └───────────────────┬────────────────────┘
                                                                   │ incidents + predictions
                                                                   ▼
                                               ┌────────────────────────────────────────┐
                                               │ ADVISOR: recommendations + NL Q&A (P4)  │──► FastAPI ──► Streamlit dashboard
                                               └────────────────────────────────────────┘
```

### The 4 agents

| Agent | Owner | Job | Day |
|---|---|---|---|
| **Sentinel** | Person 2 | Detects anomalies (rate spikes, never-seen templates, sequence surprise, error bursts, latency spikes) and attaches evidence. Finds early-warning signals. | Day 1 |
| **Skeptic** | Person 3 | Puts every anomaly on trial: seasonality, historical precedent, persistence, corroboration, known-benign. Verdict: `CONFIRMED`, `DISMISSED` or `NEEDS_MORE_EVIDENCE`. | Day 1 |
| **Oracle** | Person 3 (correlation, root cause) + Person 2 (prediction) | Groups confirmed anomalies into incidents, builds the correlation graph, ranks root causes, matches failure patterns and forecasts time to failure with a confidence range. | Day 2 |
| **Advisor** | Person 4 | **Supervisor/router** (decides what runs next), NL question answering with citations, actionable recommendations. | Day 1 (router) + Day 2 |

**Data layer (Person 1)** is deliberately *not* an agent: parsing is deterministic code. Agents read data only through `logpulse.data.store`.

### Design rules (everyone)

1. **The LLM never reads raw logs.** Gemini only receives compact evidence packets (`EvidenceRef` lists, counts, check results).
2. **No citation, no claim.** Every anomaly, verdict, root cause, prediction and recommendation carries `evidence: list[EvidenceRef]` pointing to real `event_id`s.
3. **No label leakage.** Detection, trial and prediction code must **never** read `is_alert`, `alert_type` or `alert_count`. Those columns exist only for ground truth and evaluation.
4. **Time-based split only.** Fit on data before `split.train_end`, evaluate after it. Never split randomly.
5. **Deterministic first, LLM second.** Every agent must work with `LOGPULSE_LLM_MODE=off`. The LLM adds explanation and wording, it is never required for the pipeline to run.
6. **Redact before sending to Gemini** (IPs, tenant IDs, tokens). See `logpulse/llm/redact.py`.

---

## 2. Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.11 |
| Agent orchestration | **LangGraph** (`langgraph>=1.0`) |
| LLM | **Gemini API** (`GEMINI_API_KEY`, model from `GEMINI_MODEL`) via our own small client ported from RecoverIT |
| Data | pandas + pyarrow (Parquet), optional DuckDB for ad-hoc queries |
| Template mining | `drain3` for OpenStack and for unseen BGL lines |
| ML / stats | numpy, scipy, scikit-learn, statsmodels, networkx, lightgbm (Day 2) |
| API | FastAPI + uvicorn |
| Dashboard | Streamlit + plotly |
| Packaging | `docker compose up` (Day 2) |

---

## 3. Repository layout and ownership

Each person **only creates or edits files inside the folders they own**. That is what makes the 4-branch merge conflict-free.

```
LogPulse/
├── architecture.md, implementation.md, personN_plan_day1.md      # docs (P4 maintains)
├── pyproject.toml, requirements.txt, .gitignore, .env.example     # P4 only (scaffold)
├── README.md                                                      # P4 only
├── logpulse/
│   ├── __init__.py                     # empty (scaffold)
│   ├── config.py                       # SHARED, verbatim from §5 (scaffold)
│   ├── contracts.py                    # SHARED, verbatim from §6 (scaffold)
│   ├── io.py                           # SHARED, verbatim from §7 (scaffold)
│   ├── data/                           # PERSON 1
│   │   ├── bgl_parser.py, openstack_parser.py, templates.py
│   │   ├── metrics.py, incidents.py, split.py, store.py
│   │   ├── profile.py, build.py, validate.py
│   │   └── (Day 2) replay.py, evaluate.py, chaos.py
│   ├── agents/
│   │   ├── sentinel/                   # PERSON 2
│   │   │   ├── baseline.py, detectors.py, sequence_model.py
│   │   │   ├── evidence.py, early_warning.py, agent.py
│   │   ├── skeptic/                    # PERSON 3
│   │   │   ├── checks.py, scoring.py, trial.py, agent.py
│   │   │   └── weights.json
│   │   ├── oracle/
│   │   │   ├── timeline.py, correlation.py, root_cause.py, agent.py   # PERSON 3
│   │   │   └── patterns.py, forecast.py, prediction.py                # PERSON 2 (Day 2)
│   │   └── advisor/                    # PERSON 4
│   │       ├── router.py, tools.py, citations.py, safety.py
│   │       ├── qa.py, recommend.py, prompts.py, agent.py
│   ├── llm/                            # PERSON 4
│   │   ├── gemini.py, recorded.py, redact.py, client.py
│   ├── graph/                          # PERSON 4
│   │   ├── state.py, stubs.py, nodes.py, builder.py, run.py
│   └── api/                            # PERSON 4
│       └── server.py
├── dashboard/                          # PERSON 4
│   └── app.py, components/…
├── scripts/                            # each person prefixes files: p1_*, p2_*, p3_*, p4_*
├── notebooks/                          # each person prefixes files: p1_*, p2_*, …
├── tests/
│   ├── data/        # PERSON 1
│   ├── sentinel/    # PERSON 2
│   ├── skeptic/     # PERSON 3
│   ├── oracle/      # PERSON 3 + PERSON 2 (separate files)
│   └── advisor/     # PERSON 4
├── data/            # GITIGNORED: raw/ and processed/
└── outputs/         # GITIGNORED: JSON results each agent writes
```

**Shared files (`config.py`, `contracts.py`, `io.py`, `requirements.txt`, `pyproject.toml`)** are committed once to `main` by Person 4 before anyone branches. Do not edit them on your branch. If you need a new field or dependency, ask Person 4: they update `main`, and everyone runs `git merge main` into their branch.

---

## 4. Git workflow

```
main ──(P4 pushes scaffold: config.py, contracts.py, io.py, requirements, folders)──┐
  ├── person1   (data layer)                                                        │
  ├── person2   (sentinel; Day 2: oracle prediction)                                │
  ├── person3   (skeptic; Day 2: oracle correlation + root cause)                   │
  ├── person4   (llm, graph, advisor, api, dashboard)                               │
  └── integration  ◄── merged at end of Day 1 and Day 2, in order P1 → P2 → P3 → P4
```

1. Person 4 pushes the scaffold to `main` (first 30 minutes of Day 1).
2. Everyone: `git checkout main && git pull && git checkout -b personN`.
3. Commit small and often; push your branch at every handoff (`git push -u origin personN`).
4. Data files are **gitignored**. Hand off `data/processed/` and `outputs/` via the team drive (zip) or regenerate with the owner's build script.
5. Integration: `git checkout integration && git merge person1 && git merge person2 && git merge person3 && git merge person4`, then `pytest` and `python -m logpulse.graph.run --dataset bgl --source sample`.

---

## 5. `logpulse/config.py` (SHARED, verbatim)

```python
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
SOURCES = ("sample", "full")          # sample = Loghub 2k files, full = complete dataset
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
```

---

## 6. `logpulse/contracts.py` (SHARED, verbatim)

DataFrame schemas are documented as column lists (Section 6.1). Agent inputs and outputs are Pydantic models (Section 6.2).

### 6.1 Table schemas (Parquet files written by Person 1)

**`events.parquet`**: one row per log line.

| Column | Type | BGL | OpenStack |
|---|---|---|---|
| `event_id` | str | `bgl:{line_no}` | `openstack:{file_tag}:{line_no}` |
| `dataset` | str | `bgl` | `openstack` |
| `line_no` | int64 | line number in source file (1-based) | line number in its file |
| `timestamp` | datetime64[ns, UTC] | from the full timestamp field | from date + time |
| `component` | str | rack, e.g. `R02` (`UNKNOWN` if no location) | service, e.g. `nova-compute` |
| `location` | str | full location, e.g. `R02-M1-N0-C:J12-U11` | same as component |
| `source` | str | facility: `KERNEL`, `APP`, `MMCS`, `DISCOVERY`, `HARDWARE`, … | logger, e.g. `nova.compute.manager` |
| `level` | str | normalized: `INFO`/`WARNING`/`ERROR`/`FATAL` | normalized |
| `raw_level` | str | original (`SEVERE`, `FAILURE`, …) | original |
| `template_id` | str | `bgl_T{n}` | `openstack_T{n}` |
| `template` | str | template text with `<*>` | template text |
| `message` | str | free-text message part | free-text message part |
| `request_id` | str or null | null | `req-…` |
| `instance_id` | str or null | null | VM uuid from `[instance: …]` |
| `latency_s` | float or NaN | NaN | `time: 0.247` on API lines |
| `status_code` | float or NaN | NaN | `status: 200` on API lines |
| `duration_s` | float or NaN | NaN | `Took 19.05 seconds to …` |
| `is_alert` | bool | label ≠ `-` | instance in `anomaly_labels.txt` |
| `alert_type` | str or null | BGL tag, e.g. `KERNDTLB` | `injected_failure` |

Level normalization: `INFO→INFO`, `WARNING/WARN→WARNING`, `ERROR/SEVERE→ERROR`, `FATAL/FAILURE/CRITICAL→FATAL`.

**`templates.parquet`**: `template_id, dataset, template, count, first_seen (UTC), last_seen (UTC), dominant_level`.

**`metrics.parquet`**: one row per (`window_start`, `component`), window from `WINDOW_BY_DATASET`.

| Column | Meaning |
|---|---|
| `window_start` | datetime64[ns, UTC] |
| `dataset`, `component` | as in events |
| `event_count` | lines in window |
| `info_count`, `warning_count`, `error_count`, `fatal_count` | per normalized level |
| `error_rate` | `(error_count + fatal_count) / event_count` (0 if no events) |
| `unique_templates` | distinct template_ids in window |
| `new_template_count` | templates whose `first_seen` falls in this window |
| `corrected_error_count` | BGL: messages containing `corrected` or starting `CE sym` (correctable hardware errors). OpenStack: 0 |
| `latency_p95_s` | OpenStack API p95 of `latency_s`; NaN for BGL |
| `http_4xx_count`, `http_5xx_count` | OpenStack API status counts; 0 for BGL |
| `duration_p95_s` | OpenStack p95 of `duration_s`; NaN for BGL |
| `alert_count` | **ground truth only, never use in detection** |

**`incidents.parquet`** (ground truth, for evaluation and failure-pattern mining only):
`incident_id, dataset, component, start_ts, end_ts, alert_count, alert_types (list[str]), first_event_id`.

**`split.json`**: `{"dataset": "bgl", "source": "full", "start": iso, "train_end": iso, "end": iso}`.

### 6.2 Pydantic models (copy this file exactly)

```python
"""Shared contracts. Do not edit on a person branch; ask Person 4."""
from __future__ import annotations

import operator
from datetime import datetime
from enum import Enum
from typing import Annotated, Any, Literal, Optional, TypedDict

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0"

EVENT_COLUMNS = [
    "event_id", "dataset", "line_no", "timestamp", "component", "location", "source",
    "level", "raw_level", "template_id", "template", "message", "request_id", "instance_id",
    "latency_s", "status_code", "duration_s", "is_alert", "alert_type",
]
METRIC_COLUMNS = [
    "window_start", "dataset", "component", "event_count", "info_count", "warning_count",
    "error_count", "fatal_count", "error_rate", "unique_templates", "new_template_count",
    "corrected_error_count", "latency_p95_s", "http_4xx_count", "http_5xx_count",
    "duration_p95_s", "alert_count",
]
TEMPLATE_COLUMNS = ["template_id", "dataset", "template", "count", "first_seen", "last_seen", "dominant_level"]
INCIDENT_COLUMNS = ["incident_id", "dataset", "component", "start_ts", "end_ts", "alert_count", "alert_types", "first_event_id"]
LEAKY_COLUMNS = ("is_alert", "alert_type", "alert_count")   # never use in detection/trial/prediction


class Severity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class DetectorType(str, Enum):
    RATE_SPIKE = "rate_spike"                # event_count / error_count far above baseline
    ERROR_BURST = "error_burst"              # error_rate jump within a component
    NEW_TEMPLATE = "new_template"            # template never seen in training period
    SEQUENCE_SURPRISE = "sequence_surprise"  # unlikely next-event under n-gram model
    LATENCY_SPIKE = "latency_spike"          # OpenStack latency/duration p95 above baseline
    CORRECTED_ERROR_TREND = "corrected_error_trend"  # BGL correctable errors rising


class Verdict(str, Enum):
    CONFIRMED = "CONFIRMED"
    DISMISSED = "DISMISSED"
    NEEDS_MORE_EVIDENCE = "NEEDS_MORE_EVIDENCE"


class AgentName(str, Enum):
    SENTINEL = "sentinel"
    SKEPTIC = "skeptic"
    ORACLE = "oracle"
    ADVISOR = "advisor"


class EvidenceRef(BaseModel):
    """Pointer to one real log line. The only way any agent cites data."""
    event_id: str
    timestamp: datetime
    component: str
    template_id: str
    level: str
    snippet: str = Field(max_length=240, description="message text, truncated, redacted")


class Anomaly(BaseModel):
    """Produced by Sentinel."""
    anomaly_id: str                      # f"{dataset}:{detector}:{component}:{window_start:%Y%m%dT%H%M}"
    dataset: str
    component: str
    detector: DetectorType
    window_start: datetime
    window_end: datetime
    metric_name: str                     # column name in metrics.parquet or "template"/"sequence"
    observed: float
    expected: float                      # baseline value
    score: float                         # robust z-score or surprise (higher = more anomalous)
    severity: Severity
    template_ids: list[str] = []
    summary: str                         # one sentence, deterministic
    evidence: list[EvidenceRef] = []


class EarlyWarning(BaseModel):
    """Produced by Sentinel: a signal that historically precedes incidents."""
    signal_id: str                       # f"{dataset}:{detector}:{template_id or metric_name}"
    dataset: str
    detector: DetectorType
    template_id: Optional[str] = None
    metric_name: Optional[str] = None
    support: int                         # incidents preceded by this signal (train period)
    precision: float                     # P(incident within lookback | signal)
    median_lead_minutes: float
    description: str
    examples: list[EvidenceRef] = []


class CheckResult(BaseModel):
    """One Skeptic check. points_to_real=True means the check supports a real problem."""
    name: Literal["seasonality", "historical_precedent", "persistence", "corroboration", "known_benign"]
    points_to_real: bool
    weight: float
    detail: str
    value: Optional[float] = None


class TrialResult(BaseModel):
    """Produced by Skeptic."""
    anomaly_id: str
    verdict: Verdict
    confidence: float = Field(ge=0, le=1)
    real_score: float                    # weighted sum, see skeptic/weights.json
    checks: list[CheckResult]
    prosecution: list[str]               # arguments that it is real
    defense: list[str]                   # arguments that it is normal
    rationale: str                       # deterministic text; LLM may rewrite it
    evidence: list[EvidenceRef] = []
    llm_used: bool = False


class TimelineEvent(BaseModel):
    timestamp: datetime
    component: str
    kind: Literal["anomaly", "log", "prediction", "incident"]
    ref_id: str                          # anomaly_id / event_id / prediction_id
    label: str


class CorrelationEdge(BaseModel):
    source: str                          # component (or template_id)
    target: str
    lag_seconds: float
    strength: float                      # 0..1
    method: Literal["lagged_xcorr", "request_trace", "co_occurrence"]


class RootCause(BaseModel):
    component: str
    template_id: Optional[str] = None
    score: float                         # 0..1, higher = more likely root
    explanation: str
    evidence: list[EvidenceRef] = []


class CorrelatedIncident(BaseModel):
    """Produced by Oracle (correlation part)."""
    incident_id: str                     # f"inc:{dataset}:{start:%Y%m%dT%H%M}:{n}"
    dataset: str
    start: datetime
    end: datetime
    components: list[str]
    anomaly_ids: list[str]
    edges: list[CorrelationEdge] = []
    root_causes: list[RootCause] = []    # ranked, best first
    timeline: list[TimelineEvent] = []


class PatternMatch(BaseModel):
    pattern_id: str
    steps: list[str]                     # template_ids in order
    steps_matched: int
    historical_failure_rate: float       # 0..1
    support: int


class Prediction(BaseModel):
    """Produced by Oracle (prediction part)."""
    prediction_id: str                   # f"pred:{dataset}:{component}:{as_of:%Y%m%dT%H%M}"
    dataset: str
    component: str
    as_of: datetime
    risk_score: float = Field(ge=0, le=1)
    risk_level: RiskLevel
    ttf_minutes: Optional[float] = None  # point estimate of time to failure
    ttf_lower_minutes: Optional[float] = None
    ttf_upper_minutes: Optional[float] = None
    interval_confidence: float = 0.9
    matched_pattern: Optional[PatternMatch] = None
    incident_id: Optional[str] = None
    explanation: str
    evidence: list[EvidenceRef] = []


class Recommendation(BaseModel):
    """Produced by Advisor. Shape follows RecoverIT's RemediationStep/Plan."""
    recommendation_id: str
    target_id: str                       # incident_id or prediction_id
    title: str
    steps: list[str]                     # human actions, never shell commands
    rationale: str
    expected_impact: str
    expected_recovery_minutes: Optional[float] = None
    risk: RiskLevel
    confidence: float = Field(ge=0, le=1)
    requires_human_approval: bool = True
    blocked: bool = False
    blocked_reason: Optional[str] = None
    evidence: list[EvidenceRef] = []


class RouteDecision(BaseModel):
    """Logged by the Advisor router every time it chooses the next step."""
    at_node: str
    next_node: str
    reason: str


class AdvisorAnswer(BaseModel):
    question: str
    answer: str
    agents_consulted: list[AgentName]
    cited_event_ids: list[str]
    recommendations: list[Recommendation] = []
    unsupported_claims_removed: int = 0


class PipelineState(TypedDict, total=False):
    """LangGraph state. Nodes return a dict with only the keys they change."""
    mode: Literal["monitor", "qa"]
    dataset: str
    source: str
    window_start: datetime
    window_end: datetime
    lookback_minutes: int
    anomalies: list[Anomaly]
    trials: list[TrialResult]
    confirmed: list[Anomaly]
    needs_evidence: list[Anomaly]
    incidents: list[CorrelatedIncident]
    predictions: list[Prediction]
    recommendations: list[Recommendation]
    question: Optional[str]
    answer: Optional[AdvisorAnswer]
    retry_count: int
    route_log: Annotated[list[RouteDecision], operator.add]
    errors: Annotated[list[str], operator.add]
```

---

## 7. `logpulse/io.py` (SHARED, verbatim)

```python
"""Shared JSON helpers so every agent writes outputs the same way."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

M = TypeVar("M", bound=BaseModel)


def save_models(path: Path, models: list[BaseModel]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([m.model_dump(mode="json") for m in models], indent=2), encoding="utf-8")
    return path


def load_models(path: Path, model_cls: type[M]) -> list[M]:
    if not path.exists():
        return []
    return [model_cls.model_validate(x) for x in json.loads(path.read_text(encoding="utf-8"))]


def save_json(path: Path, data: dict | list) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return path


def load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))
```

### Output files (each agent writes, dashboard and graph read)

| File (`outputs/{source}/{dataset}/…`) | Writer | Model |
|---|---|---|
| `profile.json` | P1 `logpulse.data.profile` | dict (Section 8.1) |
| `anomalies.json` | P2 Sentinel | `list[Anomaly]` |
| `early_warnings.json` | P2 Sentinel | `list[EarlyWarning]` |
| `trials.json` | P3 Skeptic | `list[TrialResult]` |
| `incidents.json` | P3 Oracle | `list[CorrelatedIncident]` |
| `predictions.json` | P2 Oracle | `list[Prediction]` |
| `recommendations.json` | P4 Advisor | `list[Recommendation]` |
| `route_log.json` | P4 graph | `list[RouteDecision]` |
| `failure_patterns.json` | P2 `patterns.save_patterns` | `list[FailurePattern]` |
| `ttf_model.pkl` | P2 `forecast.save_ttf_model` | `TTFModel` (pickle) |
| `backtest_predictions.json` | P2 `prediction.backtest` | `list[Prediction]` |
| `health.json` | `graph.run.save_outputs` (calls P2 `component_health`) | `list[ComponentHealth]` |
| `evidence_graphs.json` | `graph.run.save_outputs` (from `run_oracle`, P3) | `list[EvidenceGraph]` |
| `demo_scenario.json` | P1 `replay.select_demo_incident` | `DemoScenario` (`save_json(model.model_dump(mode="json"))`) |
| `replay.json` | P1 `replay.run_replay` | `list[ReplayFrame]` |
| `scorecard.json` | P1 `evaluate.build_scorecard` | `Scorecard` (single object) |
| `report.md` | P4 `advisor.report.write_report` | Markdown |

---

## 8. Module contracts (fixed names, inputs, outputs)

Notation: `df[events]` means a DataFrame with `EVENT_COLUMNS`, `df[metrics]` with `METRIC_COLUMNS`, and so on. All timestamps are timezone-aware UTC.

### 8.1 Data layer: Person 1 (`logpulse/data/`)

| Function | Input | Output | Job |
|---|---|---|---|
| `bgl_parser.parse_bgl_line(line: str, line_no: int) -> dict \| None` | one raw line | dict with event columns except template fields | split the 10 BGL fields, normalize level, derive rack |
| `bgl_parser.parse_bgl_file(path: Path, limit: int \| None = None) -> pd.DataFrame` | `BGL.log` or `BGL_2k.log` | `df[events]` without template columns | stream-parse the file |
| `openstack_parser.parse_openstack_line(line: str, line_no: int, file_tag: str) -> dict \| None` | one raw line | dict | extract service, request_id, instance_id, latency, status, duration |
| `openstack_parser.parse_openstack_files(paths: list[Path]) -> pd.DataFrame` | normal + abnormal logs | `df[events]` without template columns | parse all files, sort by timestamp |
| `openstack_parser.load_openstack_labels(path: Path) -> set[str]` | `anomaly_labels.txt` | instance uuids | ground truth |
| `templates.assign_templates(df: pd.DataFrame, dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]` | events without templates | (`df[events]`, `df[templates]`) | Drain3 (or AIT/Loghub templates for BGL) |
| `metrics.build_window_metrics(events: pd.DataFrame, dataset: str, window: str \| None = None) -> pd.DataFrame` | `df[events]` | `df[metrics]` | per component per window |
| `incidents.build_ground_truth_incidents(events: pd.DataFrame, dataset: str) -> pd.DataFrame` | `df[events]` | `df[incidents]` | group alert lines into incidents |
| `split.compute_split(events: pd.DataFrame, dataset: str, source: str) -> dict` | `df[events]` | split dict | time-based split, writes `split.json` |
| `build.build_dataset(dataset: str, source: str) -> None` | CLI: `python -m logpulse.data.build --dataset bgl --source sample` | writes all Parquet + `split.json` | end-to-end build |
| `profile.dataset_profile(dataset: str, source: str) -> dict` | processed files | dict: `n_events, start, end, components, levels, top_templates, alert_share, incidents, sources` | EDA for dashboard and checkpoint |

**Store API (`logpulse/data/store.py`)**: the only way agents read data. Results are cached in memory.

```python
def load_events(dataset: str, source: str = DEFAULT_SOURCE, start: datetime | None = None,
                end: datetime | None = None, components: list[str] | None = None) -> pd.DataFrame
def load_metrics(dataset: str, source: str = DEFAULT_SOURCE, start=None, end=None, components=None) -> pd.DataFrame
def load_templates(dataset: str, source: str = DEFAULT_SOURCE) -> pd.DataFrame
def load_incidents(dataset: str, source: str = DEFAULT_SOURCE) -> pd.DataFrame          # ground truth
def load_split(dataset: str, source: str = DEFAULT_SOURCE) -> dict
def get_events_by_ids(event_ids: list[str], source: str = DEFAULT_SOURCE) -> pd.DataFrame
def get_time_range(dataset: str, source: str = DEFAULT_SOURCE) -> tuple[datetime, datetime]
def to_evidence(rows: pd.DataFrame, max_items: int = 5) -> list[EvidenceRef]           # truncates + redacts snippet
```

Day 2 (Person 1): `replay.iter_windows(dataset, source, start, end, step: str) -> Iterator[tuple[datetime, datetime]]`, `evaluate.evaluate_predictions(predictions, incidents) -> dict` (lead time, precision, recall), `evaluate.evaluate_trials(trials, anomalies, incidents) -> dict` (false alarms removed), `chaos.inject_precursor(events, pattern_steps, at) -> pd.DataFrame`.

### 8.2 Sentinel: Person 2 (`logpulse/agents/sentinel/`)

| Function | Input | Output |
|---|---|---|
| `baseline.fit_baseline(metrics: pd.DataFrame, train_end: datetime, templates: pd.DataFrame \| None = None) -> Baseline` | `df[metrics]` (+ templates for the known-template set) | `Baseline` object: per (component, metric, hour_of_day) median + MAD; known template set |
| `baseline.save_baseline(b, path)` / `load_baseline(path) -> Baseline` | | pickle in `outputs/{source}/{dataset}/baseline.pkl` |
| `sequence_model.NGramModel(n=3).fit(sequences: list[list[str]])` | template_id sequences per component (train period) | fitted model |
| `sequence_model.NGramModel.surprise(seq: list[str]) -> float` | recent sequence | `-log P`, higher = more surprising |
| `detectors.detect_rate_spikes(metrics, baseline) -> list[Anomaly]` | window metrics | anomalies (`RATE_SPIKE`, `ERROR_BURST`) |
| `detectors.detect_new_templates(events, baseline) -> list[Anomaly]` | window events | `NEW_TEMPLATE` anomalies |
| `detectors.detect_sequence_surprise(events, model, threshold) -> list[Anomaly]` | window events | `SEQUENCE_SURPRISE` anomalies |
| `detectors.detect_latency_spikes(metrics, baseline) -> list[Anomaly]` | OpenStack metrics | `LATENCY_SPIKE` anomalies |
| `detectors.detect_corrected_error_trend(metrics, baseline) -> list[Anomaly]` | BGL metrics | `CORRECTED_ERROR_TREND` anomalies |
| `evidence.attach_evidence(anomaly, events, k=5) -> Anomaly` | anomaly + window events | anomaly with `evidence` filled (most relevant lines first) |
| `agent.sentinel_scan(dataset, source, start, end, widen_minutes=0) -> list[Anomaly]` | time window | deduplicated, severity-ranked anomalies |
| `agent.run_sentinel(state: PipelineState) -> dict` | state | `{"anomalies": [...]}` (LangGraph node; widens window by `state["retry_count"] * lookback` when retried) |
| `early_warning.find_early_warnings(dataset, source) -> list[EarlyWarning]` | train period | signals that precede incidents |

Severity rule: `score >= 8 → CRITICAL`, `>= 5 → HIGH`, `>= 3.5 → MEDIUM`, else `LOW`. Anomalies with score < 3.5 are not emitted.

### 8.3 Skeptic: Person 3 (`logpulse/agents/skeptic/`)

| Function | Input | Output |
|---|---|---|
| `checks.check_seasonality(anomaly, metrics) -> CheckResult` | anomaly + ≥7 days (BGL) / full train (OpenStack) metrics | real if the same hour-of-day is normally quiet |
| `checks.check_historical_precedent(anomaly, metrics, incidents_train, lookback_minutes) -> CheckResult` | anomaly + **train-period** ground truth | real if similar spikes in train were followed by incidents |
| `checks.check_persistence(anomaly, metrics) -> CheckResult` | anomaly + next/previous windows | real if it is a trend (≥2 consecutive windows), not a single blip |
| `checks.check_corroboration(anomaly, all_anomalies) -> CheckResult` | other anomalies in ±15 min | real if another detector or component agrees |
| `checks.build_benign_templates(events_train, templates, incidents_train, lookback_minutes) -> list[str]` | train period | benign template ids, saved to `benign_templates.json` |
| `checks.check_known_benign(anomaly, benign_templates: set[str]) -> CheckResult` | benign list | normal if all the anomaly's templates are benign (frequent INFO/WARNING that doesn't precede incidents) |
| `scoring.score_checks(checks: list[CheckResult], severity: Severity, weights: dict \| None = None) -> tuple[float, Verdict, float]` | checks | `(real_score, verdict, confidence)` using `weights.json` |
| `trial.put_on_trial(anomaly, ctx: TrialContext) -> TrialResult` | anomaly + context | deterministic verdict |
| `trial.explain_with_llm(result: TrialResult, anomaly: Anomaly) -> TrialResult` | result | `rationale` rewritten by Gemini, `llm_used=True`; returns input unchanged if LLM off/fails |
| `agent.skeptic_review(anomalies, dataset, source, use_llm=True) -> list[TrialResult]` | anomalies | trials |
| `agent.run_skeptic(state) -> dict` | state | `{"trials": [...], "confirmed": [...], "needs_evidence": [...]}` |

`TrialContext` is a dataclass in `trial.py`: `metrics, templates, incidents_train, all_anomalies, benign_templates, lookback_minutes`; built by `trial.build_trial_context(dataset, source, anomalies)`.

Verdict rule (default `weights.json`): `real_score >= 0.6 → CONFIRMED`, `<= 0.35 → DISMISSED`, else `NEEDS_MORE_EVIDENCE`. `real_score = Σ weight·(1 if points_to_real else 0) / Σ weight + severity_bonus`, clipped to 0..1.

### 8.4 Oracle: Person 3 (correlation) + Person 2 (prediction), Day 2

| Function | Owner | Input | Output |
|---|---|---|---|
| `timeline.build_timeline(anomalies, events, predictions=None) -> list[TimelineEvent]` | P3 | | sorted timeline |
| `correlation.group_into_incidents(confirmed: list[Anomaly], gap_minutes: int) -> list[CorrelatedIncident]` | P3 | confirmed anomalies | incidents (no root cause yet) |
| `correlation.build_correlation_graph(metrics, components, max_lag_minutes) -> nx.DiGraph` | P3 | metrics | edges with `lag_seconds`, `strength` |
| `correlation.trace_requests(events, request_ids) -> list[CorrelationEdge]` | P3 | OpenStack events | service-to-service edges by shared `request_id`/`instance_id` |
| `root_cause.rank_root_causes(incident, graph, events) -> list[RootCause]` | P3 | | ranked roots (earliest anomaly + PageRank on reversed graph) |
| `patterns.mine_failure_patterns(events, incidents, lookback_minutes, max_len=5, min_support=3) -> list[FailurePattern]` | P2 | train period | precursor patterns ("Failure DNA") |
| `patterns.match_patterns(recent_events, patterns) -> list[PatternMatch]` | P2 | last lookback window | partial matches |
| `forecast.fit_ttf_model(features, targets) -> TTFModel` | P2 | train | model + conformal residuals |
| `forecast.predict_ttf(model, features, alpha=0.1) -> tuple[float, float, float]` | P2 | | `(point, lower, upper)` minutes |
| `prediction.predict_failures(dataset, source, as_of, confirmed, incidents) -> list[Prediction]` | P2 | | predictions with risk + interval + evidence |
| `agent.run_oracle(state) -> dict` | P3 | state | `{"incidents": [...], "predictions": [...]}` (calls P2's `predict_failures`) |

### 8.5 Advisor, LLM, graph: Person 4

| Function | Input | Output |
|---|---|---|
| `llm.client.get_llm_client() -> LLMClient \| None` | env `LOGPULSE_LLM_MODE` | `GeminiClient`, `RecordedLLMClient` or `None` (off) |
| `llm.client.complete_json(prompt: str, schema: type[BaseModel], system: str \| None = None) -> BaseModel \| None` | prompt + Pydantic schema | validated model or `None` on failure (cached by prompt hash) |
| `llm.client.complete_text(prompt: str, system: str \| None = None) -> str \| None` | prompt | text or `None` |
| `llm.redact.redact_text(text: str) -> str` | text | IPs, UUID tenants, tokens masked |
| `advisor.router.decide_after_skeptic(state) -> dict` | state | LangGraph **node** `advisor_route`: returns `{"route_log": [RouteDecision], "retry_count": n}` |
| `advisor.router.route_after_skeptic(state) -> Literal["oracle", "sentinel", "end"]` | state | conditional-edge function: returns `state["route_log"][-1].next_node` |
| `advisor.router.route_question(question: str) -> list[AgentName]` | NL question | agents/tools to consult (Gemini, with keyword fallback) |
| `advisor.tools.*` | | thin wrappers over `store` + output files (`get_anomalies`, `get_trials`, `get_incidents`, `get_predictions`, `get_events`, `get_metrics`) |
| `advisor.citations.validate_answer(answer_text, cited_ids, known_ids) -> tuple[str, list[str], int]` | | answer with unsupported sentences removed |
| `advisor.safety.sanitize_recommendation(rec) -> Recommendation` | | blocks shell commands/secrets, low confidence → `blocked=True` (ported from RecoverIT) |
| `advisor.recommend.recommend_actions(incident, prediction) -> list[Recommendation]` (Day 2) | | grounded recommendations |
| `advisor.qa.answer_question(question, dataset, source) -> AdvisorAnswer` (Day 2) | | cited answer |
| `graph.builder.build_monitoring_graph() -> CompiledStateGraph` | | sentinel → skeptic → router → oracle → advisor |
| `graph.builder.build_qa_graph() -> CompiledStateGraph` | | advisor plans → tools → answer |
| `graph.run.run_monitoring(dataset, source, start, end) -> PipelineState` | | full pipeline run, writes outputs |
| `api.server` FastAPI | | `GET /api/{dataset}/profile`, `/anomalies`, `/trials`, `/incidents`, `/predictions`, `/recommendations`, `/route_log`; `POST /api/{dataset}/run`, `POST /api/{dataset}/ask` |

---

## 9. LangGraph workflow

### 9.1 Monitoring graph (Advisor routes)

```
START → sentinel → skeptic → advisor_route ──"oracle"──► oracle → advisor_recommend → END
                     ▲                  │
                     └────"sentinel"────┘  (only NEEDS_MORE_EVIDENCE and retry_count < MAX_EVIDENCE_RETRIES)
                                        └──"end"──► END   (nothing confirmed)
```

LangGraph conditional-edge functions cannot write state, so routing is split in two: the node `advisor_route` (`decide_after_skeptic`) makes and logs the decision, and the edge function `route_after_skeptic` just reads `route_log[-1].next_node`.

Decision rules (deterministic, so the demo is repeatable):

1. If any `needs_evidence` and `retry_count < MAX_EVIDENCE_RETRIES` → `"sentinel"` (increment `retry_count`; Sentinel widens its window).
2. Else if any `confirmed` → `"oracle"`.
3. Else → `"end"`.

Every decision is appended to `route_log` with a human-readable reason. The dashboard shows it as the "agent conversation".

### 9.2 Q&A graph (Advisor routes with Gemini)

```
START → advisor_plan (route_question) → advisor_gather (calls tools for chosen agents) → advisor_answer → END
```

The answer must cite `event_id`s; `validate_answer` removes sentences without valid citations.

### 9.3 Until integration: stubs

`logpulse/graph/stubs.py` (Person 4) has `stub_run_sentinel`, `stub_run_skeptic`, `stub_run_oracle` with the exact node signatures. They load whatever JSON exists in `outputs/` (or return empty lists). `graph/nodes.py` imports the real function if importable, else the stub:

```python
try:
    from logpulse.agents.sentinel.agent import run_sentinel
except ImportError:
    from logpulse.graph.stubs import stub_run_sentinel as run_sentinel
```

After the merge, the real implementations are picked up automatically.

---

## 10. Reuse from RecoverIT

We reuse proven pieces from the team's earlier project (`pandeadwait/RecoverIT`, branch `remediation-integration`). **Port, don't import**: copy the code into our module, strip RecoverIT contracts, keep credit in the file docstring.

| RecoverIT file | What we take | Goes to | Owner |
|---|---|---|---|
| `reasoning/provider/clients.py` → `GeminiClient` | async Gemini REST call, JSON mode, token usage | `logpulse/llm/gemini.py` | P4 |
| `reasoning/provider/llm_provider.py` → `LLMClient`, `LLMResponse` | client protocol + response dataclass | `logpulse/llm/gemini.py` | P4 |
| `reasoning/provider/recorded_provider.py` | replay-from-fixture idea | `logpulse/llm/recorded.py` (`RecordedLLMClient`) | P4 |
| `evidence/security/redaction.py` → `Redactor` patterns | secret/token/URL patterns | `logpulse/llm/redact.py` | P4 |
| `remediation/policies.py` → `COMMAND_SYNTAX_PATTERNS`, `SECRET_PATTERNS`, blocked/inconclusive plan logic | safety rules for recommendations | `logpulse/agents/advisor/safety.py` | P4 |
| `contracts/remediation/schemas.py` → `RemediationStep` fields | recommendation shape | already reflected in `Recommendation` | — |
| `reasoning/hypotheses/citation_validator.py` | "every claim must cite existing evidence" rules | `logpulse/agents/advisor/citations.py` | P4 |
| `reasoning/ranking/ranking_engine.py` + `default_weights.json` | weighted support vs contradiction-penalty scoring | `logpulse/agents/skeptic/scoring.py` + `weights.json` | P3 |
| `investigation/graph/builder.py`, `routing.py` | `StateGraph` with input/output schema, `partial(node, deps)`, routing functions | `logpulse/graph/builder.py` | P4 |

Not reused: RecoverIT's collectors (Prometheus/Kubernetes/GitHub Actions) and its full contract system. They target live infrastructure, which is out of scope here.

---

## 11. Configuration and secrets

`.env.example` (committed) / `.env` (gitignored):

```
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.5-flash-lite
LOGPULSE_LLM_MODE=live        # live | recorded | off
LOGPULSE_SOURCE=sample        # sample | full
LOGPULSE_DATA_DIR=./data
LOGPULSE_OUTPUT_DIR=./outputs
```

Never commit `.env`, API keys or the `data/` folder.

---

## 12. Testing and integration checks

- Each person owns `tests/<area>/` and writes tests against the **sample** source so they run in seconds.
- Contract test every person must pass before pushing: their outputs load with `load_models(path, Model)` without errors.
- Integration smoke test (Person 4, after merge):
  `python -m logpulse.graph.run --dataset bgl --source sample` and `--dataset openstack --source sample` must finish and write every file in Section 7.
