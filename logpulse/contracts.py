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
    evidence_graphs: list[EvidenceGraph]   # written by run_oracle (P3)
    context: dict[str, Any]                # Q&A graph scratch space (P4)


class FailurePattern(BaseModel):
    """Produced by Oracle prediction (P2): an ordered precursor sequence ("Failure DNA")."""
    pattern_id: str                      # f"{dataset}:fp:{n:03d}"
    dataset: str
    steps: list[str]                     # template_ids in order, 2..5 steps
    step_labels: list[str]               # template text per step, <= 80 chars each
    support: int                         # train incidents preceded by the full pattern
    failure_rate: float = Field(ge=0, le=1)   # P(incident within lookback | full pattern seen)
    median_lead_minutes: float           # last step -> incident start
    components: list[str] = []
    examples: list[EvidenceRef] = []


class ComponentHealth(BaseModel):
    """Produced by P2 `prediction.component_health`: one tile on the dashboard."""
    dataset: str
    component: str
    as_of: datetime
    status: Literal["healthy", "watch", "at_risk", "critical"]
    risk_score: float = Field(ge=0, le=1)
    risk_level: RiskLevel
    anomalies: int = 0                   # anomalies in the last lookback window
    confirmed: int = 0
    dismissed: int = 0
    prediction_id: Optional[str] = None
    ttf_lower_minutes: Optional[float] = None
    ttf_upper_minutes: Optional[float] = None
    summary: str


class GraphNode(BaseModel):
    node_id: str                         # component name, anomaly_id, event_id or prediction_id
    kind: Literal["component", "anomaly", "event", "prediction"]
    label: str
    component: Optional[str] = None
    severity: Optional[str] = None
    is_root: bool = False


class GraphEdge(BaseModel):
    source: str
    target: str
    kind: Literal["correlates", "evidence", "precedes", "predicts", "observed_on"]
    weight: float = 1.0
    label: str = ""


class EvidenceGraph(BaseModel):
    """Produced by P3 `root_cause.build_evidence_graph`: incident -> components -> anomalies -> log lines."""
    incident_id: str
    dataset: str
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class ReplayFrame(BaseModel):
    """Produced by P1 `replay.run_replay`: one step of the time-travel demo."""
    dataset: str
    incident_id: str
    as_of: datetime
    minutes_to_incident: float           # negative before the incident starts
    anomaly_ids: list[str] = []
    confirmed_ids: list[str] = []
    dismissed_ids: list[str] = []
    predictions: list[Prediction] = []
    top_component: Optional[str] = None
    top_risk: float = 0.0
    risk_level: RiskLevel = RiskLevel.LOW
    incident_started: bool = False
    headline: str                        # e.g. "T-15: R03 risk 72%, failure in 8-19 min"


class DemoScenario(BaseModel):
    """Produced by P1 `replay.select_demo_incident`."""
    dataset: str
    source: str
    incident_id: str                     # ground-truth incident id from incidents.parquet
    component: str
    incident_start: datetime
    replay_start: datetime
    replay_end: datetime
    reason: str


class Scorecard(BaseModel):
    """Produced by P1 `evaluate.build_scorecard`."""
    dataset: str
    source: str
    incidents_in_test: int
    predictions: int
    precision: float
    recall: float
    median_lead_minutes: Optional[float] = None
    warned_share: float                  # incidents with >= 1 correct prior prediction
    baseline_median_lead_minutes: Optional[float] = None
    baseline_warned_share: Optional[float] = None
    false_alarms_sentinel_only: int
    false_alarms_after_skeptic: int
    false_alarm_reduction: float         # 1 - after / sentinel_only
    real_alerts_dismissed: int
    interval_coverage: Optional[float] = None
    chaos_injected: int = 0
    chaos_caught: int = 0
    notes: list[str] = []
