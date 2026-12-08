// Mirrors logpulse/contracts.py (Day 1 models + Day 2 D0 additions from person4_plan_day2.md).
// Keep field names identical: the API returns these models as JSON.

export type Dataset = "bgl" | "openstack";
export type Source = "sample" | "full";
export type Severity = "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
export type RiskLevel = "LOW" | "MEDIUM" | "HIGH";
export type Verdict = "CONFIRMED" | "DISMISSED" | "NEEDS_MORE_EVIDENCE";
export type AgentName = "sentinel" | "skeptic" | "oracle" | "advisor";
export type DetectorType =
  | "rate_spike"
  | "error_burst"
  | "new_template"
  | "sequence_surprise"
  | "latency_spike"
  | "corrected_error_trend";

export interface EvidenceRef {
  event_id: string;
  timestamp: string;
  component: string;
  template_id: string;
  level: string;
  snippet: string;
}

export interface Anomaly {
  anomaly_id: string;
  dataset: string;
  component: string;
  detector: DetectorType;
  window_start: string;
  window_end: string;
  metric_name: string;
  observed: number;
  expected: number;
  score: number;
  severity: Severity;
  template_ids: string[];
  summary: string;
  evidence: EvidenceRef[];
}

export interface EarlyWarning {
  signal_id: string;
  dataset: string;
  detector: DetectorType;
  template_id: string | null;
  metric_name: string | null;
  support: number;
  precision: number;
  median_lead_minutes: number;
  description: string;
  examples: EvidenceRef[];
}

export interface CheckResult {
  name: "seasonality" | "historical_precedent" | "persistence" | "corroboration" | "known_benign";
  points_to_real: boolean;
  weight: number;
  detail: string;
  value: number | null;
}

export interface TrialResult {
  anomaly_id: string;
  verdict: Verdict;
  confidence: number;
  real_score: number;
  checks: CheckResult[];
  prosecution: string[];
  defense: string[];
  rationale: string;
  evidence: EvidenceRef[];
  llm_used: boolean;
}

export interface TimelineEvent {
  timestamp: string;
  component: string;
  kind: "anomaly" | "log" | "prediction" | "incident";
  ref_id: string;
  label: string;
}

export interface CorrelationEdge {
  source: string;
  target: string;
  lag_seconds: number;
  strength: number;
  method: "lagged_xcorr" | "request_trace" | "co_occurrence";
}

export interface RootCause {
  component: string;
  template_id: string | null;
  score: number;
  explanation: string;
  evidence: EvidenceRef[];
}

export interface CorrelatedIncident {
  incident_id: string;
  dataset: string;
  start: string;
  end: string;
  components: string[];
  anomaly_ids: string[];
  edges: CorrelationEdge[];
  root_causes: RootCause[];
  timeline: TimelineEvent[];
}

export interface PatternMatch {
  pattern_id: string;
  steps: string[];
  steps_matched: number;
  historical_failure_rate: number;
  support: number;
}

export interface Prediction {
  prediction_id: string;
  dataset: string;
  component: string;
  as_of: string;
  risk_score: number;
  risk_level: RiskLevel;
  ttf_minutes: number | null;
  ttf_lower_minutes: number | null;
  ttf_upper_minutes: number | null;
  interval_confidence: number;
  matched_pattern: PatternMatch | null;
  incident_id: string | null;
  explanation: string;
  evidence: EvidenceRef[];
}

export interface Recommendation {
  recommendation_id: string;
  target_id: string;
  title: string;
  steps: string[];
  rationale: string;
  expected_impact: string;
  expected_recovery_minutes: number | null;
  risk: RiskLevel;
  confidence: number;
  requires_human_approval: boolean;
  blocked: boolean;
  blocked_reason: string | null;
  evidence: EvidenceRef[];
}

export interface RouteDecision {
  at_node: string;
  next_node: string;
  reason: string;
}

export interface AdvisorAnswer {
  question: string;
  answer: string;
  agents_consulted: AgentName[];
  cited_event_ids: string[];
  recommendations: Recommendation[];
  unsupported_claims_removed: number;
}

// ---- Day 2 additions (D0) ----

export interface FailurePattern {
  pattern_id: string;
  dataset: string;
  steps: string[];
  step_labels: string[];
  support: number;
  failure_rate: number;
  median_lead_minutes: number;
  components: string[];
  examples: EvidenceRef[];
}

export type HealthStatus = "healthy" | "watch" | "at_risk" | "critical";

export interface ComponentHealth {
  dataset: string;
  component: string;
  as_of: string;
  status: HealthStatus;
  risk_score: number;
  risk_level: RiskLevel;
  anomalies: number;
  confirmed: number;
  dismissed: number;
  prediction_id: string | null;
  ttf_lower_minutes: number | null;
  ttf_upper_minutes: number | null;
  summary: string;
}

export interface GraphNode {
  node_id: string;
  kind: "component" | "anomaly" | "event" | "prediction";
  label: string;
  component: string | null;
  severity: string | null;
  is_root: boolean;
}

export interface GraphEdge {
  source: string;
  target: string;
  kind: "correlates" | "evidence" | "precedes" | "predicts" | "observed_on";
  weight: number;
  label: string;
}

export interface EvidenceGraph {
  incident_id: string;
  dataset: string;
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface ReplayFrame {
  dataset: string;
  incident_id: string;
  as_of: string;
  minutes_to_incident: number;
  anomaly_ids: string[];
  confirmed_ids: string[];
  dismissed_ids: string[];
  predictions: Prediction[];
  top_component: string | null;
  top_risk: number;
  risk_level: RiskLevel;
  incident_started: boolean;
  headline: string;
}

export interface DemoScenario {
  dataset: string;
  source: string;
  incident_id: string;
  component: string;
  incident_start: string;
  replay_start: string;
  replay_end: string;
  reason: string;
}

export interface Scorecard {
  dataset: string;
  source: string;
  incidents_in_test: number;
  predictions: number;
  precision: number;
  recall: number;
  median_lead_minutes: number | null;
  warned_share: number;
  baseline_median_lead_minutes: number | null;
  baseline_warned_share: number | null;
  false_alarms_sentinel_only: number;
  false_alarms_after_skeptic: number;
  false_alarm_reduction: number;
  real_alerts_dismissed: number;
  interval_coverage: number | null;
  chaos_injected: number;
  chaos_caught: number;
  notes: string[];
}

export interface Profile {
  dataset: string;
  source: string;
  n_events: number;
  start: string;
  end: string;
  days: number;
  components: string[];
  levels: Record<string, number>;
  sources: Record<string, number>;
  top_templates: { template_id: string; template: string; count: number; dominant_level: string }[];
  alert_share: number;
  incidents: { total: number; train: number; test: number; median_duration_min?: number };
  events_per_day: Record<string, number> | { date: string; count: number }[];
  notes: string[];
}

export interface RunSummary {
  anomalies: number;
  trials: number;
  confirmed: number;
  needs_evidence: number;
  incidents: number;
  predictions: number;
  recommendations: number;
  route_decisions: number;
}

/** List artifacts served by GET /api/{dataset}/{artifact} (person4_plan_day2.md Phase 2). */
export interface ListArtifacts {
  anomalies: Anomaly[];
  early_warnings: EarlyWarning[];
  trials: TrialResult[];
  incidents: CorrelatedIncident[];
  predictions: Prediction[];
  recommendations: Recommendation[];
  route_log: RouteDecision[];
  health: ComponentHealth[];
  failure_patterns: FailurePattern[];
  evidence_graphs: EvidenceGraph[];
  replay: ReplayFrame[];
  backtest_predictions: Prediction[];
}

/** Single-object artifacts. */
export interface SingleArtifacts {
  profile: Profile;
  scorecard: Scorecard;
  demo_scenario: DemoScenario;
}

/** Which teammate produces each artifact: shown in empty states. */
export const ARTIFACT_OWNER: Record<keyof ListArtifacts | keyof SingleArtifacts | "report", string> = {
  anomalies: "Person 2 · Sentinel",
  early_warnings: "Person 2 · Sentinel",
  trials: "Person 3 · Skeptic",
  incidents: "Person 3 · Oracle",
  evidence_graphs: "Person 3 · Oracle",
  predictions: "Person 2 · Oracle",
  backtest_predictions: "Person 2 · Oracle",
  failure_patterns: "Person 2 · Oracle",
  health: "Person 2 · Oracle",
  recommendations: "Person 4 · Advisor",
  route_log: "Person 4 · Advisor",
  replay: "Person 1 · Replay",
  scorecard: "Person 1 · Evaluation",
  demo_scenario: "Person 1 · Replay",
  profile: "Person 1 · Data",
  report: "Person 4 · Advisor",
};
