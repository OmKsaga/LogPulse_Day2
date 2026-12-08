import type { Anomaly, HealthStatus, RiskLevel, Severity, Verdict } from "../api/types";

export const pct = (x: number | null | undefined, digits = 0) =>
  x == null || Number.isNaN(x) ? "—" : `${(x * 100).toFixed(digits)}%`;

export const num = (x: number | null | undefined) => {
  if (x == null || Number.isNaN(x)) return "—";
  if (Math.abs(x) >= 1000) return x.toLocaleString("en-US", { maximumFractionDigits: 0 });
  if (Math.abs(x) >= 100) return x.toFixed(0);
  return x.toFixed(2).replace(/\.?0+$/, "");
};

export const compact = (x: number) =>
  x >= 1_000_000 ? `${(x / 1_000_000).toFixed(1)}M` : x >= 1000 ? `${(x / 1000).toFixed(1)}k` : `${x}`;

/** Timestamps are UTC; logs are historical, so always show UTC. */
export function time(ts: string, withDate = false) {
  const d = new Date(ts);
  const hm = d.toISOString().slice(11, 16);
  return withDate ? `${d.toISOString().slice(0, 10)} ${hm}` : hm;
}
export const timeSec = (ts: string) => new Date(ts).toISOString().slice(11, 19);
export const dateTime = (ts: string) => `${new Date(ts).toISOString().slice(0, 16).replace("T", " ")} UTC`;

export const ttfRange = (lo: number | null, hi: number | null) =>
  lo == null || hi == null ? "—" : `${Math.round(lo)}–${Math.round(hi)} min`;

export const minutes = (secs: number) => (secs < 60 ? `${Math.round(secs)} s` : `${Math.round(secs / 60)} min`);

// ---------- categories (same mapping as logpulse/cli.py category_of) ----------

export type Category = "error_spikes" | "volume_spikes" | "unusual_patterns" | "hardware_trend" | "latency";

export const CATEGORY_LABEL: Record<Category, string> = {
  error_spikes: "Error spike",
  volume_spikes: "Volume spike",
  unusual_patterns: "Unusual pattern",
  hardware_trend: "Hardware trend",
  latency: "Latency spike",
};

export const CATEGORY_COLOR: Record<Category, string> = {
  error_spikes: "#f43f5e",
  volume_spikes: "#60a5fa",
  unusual_patterns: "#a78bfa",
  hardware_trend: "#fbbf24",
  latency: "#fb923c",
};

export function categoryOf(a: Anomaly): Category {
  const d = a.detector;
  if (d === "error_burst" || (d === "rate_spike" && (a.metric_name === "error_count" || a.metric_name === "fatal_count")))
    return "error_spikes";
  if (d === "rate_spike") {
    // Sentinel keeps one anomaly per component+window, so error spikes often arrive as event_count spikes.
    const errs = a.evidence.filter((e) => e.level === "ERROR" || e.level === "FATAL").length;
    return a.evidence.length && errs / a.evidence.length >= 0.5 ? "error_spikes" : "volume_spikes";
  }
  if (d === "new_template" || d === "sequence_surprise") return "unusual_patterns";
  if (d === "corrected_error_trend") return "hardware_trend";
  return "latency";
}

// ---------- color maps ----------

export const SEVERITY_STYLE: Record<Severity, string> = {
  CRITICAL: "bg-crit/15 text-crit ring-1 ring-crit/30",
  HIGH: "bg-risk/15 text-risk ring-1 ring-risk/30",
  MEDIUM: "bg-watch/15 text-watch ring-1 ring-watch/30",
  LOW: "bg-white/5 text-ink-300 ring-1 ring-white/10",
};

export const VERDICT_STYLE: Record<Verdict, string> = {
  CONFIRMED: "bg-crit/15 text-crit ring-1 ring-crit/30",
  NEEDS_MORE_EVIDENCE: "bg-watch/15 text-watch ring-1 ring-watch/30",
  DISMISSED: "bg-ok/15 text-ok ring-1 ring-ok/30",
};

export const VERDICT_LABEL: Record<Verdict, string> = {
  CONFIRMED: "Confirmed",
  NEEDS_MORE_EVIDENCE: "Needs evidence",
  DISMISSED: "Dismissed",
};

export const RISK_STYLE: Record<RiskLevel, string> = {
  HIGH: "bg-crit/15 text-crit ring-1 ring-crit/30",
  MEDIUM: "bg-risk/15 text-risk ring-1 ring-risk/30",
  LOW: "bg-ok/15 text-ok ring-1 ring-ok/30",
};

export const RISK_COLOR: Record<RiskLevel, string> = { HIGH: "#f43f5e", MEDIUM: "#fb923c", LOW: "#34d399" };

export const STATUS_META: Record<HealthStatus, { label: string; color: string; ring: string; text: string }> = {
  critical: { label: "Critical", color: "#f43f5e", ring: "ring-crit/40", text: "text-crit" },
  at_risk: { label: "At risk", color: "#fb923c", ring: "ring-risk/40", text: "text-risk" },
  watch: { label: "Watch", color: "#fbbf24", ring: "ring-watch/40", text: "text-watch" },
  healthy: { label: "Healthy", color: "#34d399", ring: "ring-ok/30", text: "text-ok" },
};

export const STATUS_ORDER: HealthStatus[] = ["critical", "at_risk", "watch", "healthy"];

export const LEVEL_COLOR: Record<string, string> = {
  FATAL: "text-crit",
  ERROR: "text-risk",
  WARNING: "text-watch",
  INFO: "text-ink-400",
};

export const riskColor = (score: number) => (score >= 0.66 ? "#f43f5e" : score >= 0.33 ? "#fb923c" : "#34d399");
