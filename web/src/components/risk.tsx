import clsx from "clsx";
import { CloudLightning, CloudSun, CloudRain, Sun, Timer } from "lucide-react";
import type { ComponentHealth, Prediction } from "../api/types";
import { RISK_COLOR, STATUS_META, pct, riskColor, ttfRange } from "../lib/format";
import { RiskPill } from "./ui";

const WEATHER = { critical: CloudLightning, at_risk: CloudRain, watch: CloudSun, healthy: Sun };

/** Semi-circle gauge, 0..1 */
export function Gauge({ value, size = 64 }: { value: number; size?: number }) {
  const r = size / 2 - 5;
  const c = Math.PI * r;
  const color = riskColor(value);
  return (
    <svg width={size} height={size / 2 + 6} viewBox={`0 0 ${size} ${size / 2 + 6}`}>
      <path d={`M5 ${size / 2} A ${r} ${r} 0 0 1 ${size - 5} ${size / 2}`} fill="none" stroke="rgba(255,255,255,0.07)" strokeWidth="6" strokeLinecap="round" />
      <path
        d={`M5 ${size / 2} A ${r} ${r} 0 0 1 ${size - 5} ${size / 2}`}
        fill="none" stroke={color} strokeWidth="6" strokeLinecap="round"
        strokeDasharray={`${c * Math.max(0.02, value)} ${c}`} style={{ transition: "stroke-dasharray .6s ease" }}
      />
      <text x={size / 2} y={size / 2 + 2} textAnchor="middle" fontSize="13" fontWeight="600" fill="#e8edf7">
        {Math.round(value * 100)}%
      </text>
    </svg>
  );
}

export function HealthTile({ h, onClick, active }: { h: ComponentHealth; onClick?: () => void; active?: boolean }) {
  const meta = STATUS_META[h.status];
  const Icon = WEATHER[h.status];
  return (
    <button
      onClick={onClick}
      className={clsx(
        "card group relative w-full overflow-hidden p-4 text-left transition-all hover:-translate-y-0.5 hover:border-white/15",
        active && "ring-2 ring-pulse-400/60",
      )}
    >
      <div className="pointer-events-none absolute -right-8 -top-8 h-24 w-24 rounded-full opacity-20 blur-2xl" style={{ background: meta.color }} />
      <div className="flex items-start justify-between">
        <div>
          <div className="text-[15px] font-semibold text-ink-100">{h.component}</div>
          <div className={clsx("mt-0.5 flex items-center gap-1 text-xs font-medium", meta.text)}>
            <span className={clsx("h-1.5 w-1.5 rounded-full", h.status === "critical" && "pulse-ring")} style={{ background: meta.color }} />
            {meta.label}
          </div>
        </div>
        <Icon className="h-6 w-6" style={{ color: meta.color }} strokeWidth={1.6} />
      </div>
      <div className="mt-3 flex items-end justify-between gap-2">
        <Gauge value={h.risk_score} size={70} />
        <div className="text-right">
          {h.ttf_lower_minutes != null ? (
            <>
              <div className="label">Failure in</div>
              <div className="text-sm font-semibold tabular-nums text-ink-100">{ttfRange(h.ttf_lower_minutes, h.ttf_upper_minutes)}</div>
            </>
          ) : (
            <div className="text-xs text-ink-500">no failure forecast</div>
          )}
        </div>
      </div>
      <div className="mt-3 border-t border-white/5 pt-2 text-[11.5px] leading-4 text-ink-400">{h.summary}</div>
    </button>
  );
}

export function ForecastCard({ p, onClick, active }: { p: Prediction; onClick?: () => void; active?: boolean }) {
  const m = p.matched_pattern;
  return (
    <button
      onClick={onClick}
      className={clsx("card w-full p-4 text-left transition-all hover:border-white/15", active && "ring-2 ring-pulse-400/60")}
    >
      <div className="flex items-center justify-between">
        <span className="text-[15px] font-semibold text-ink-100">{p.component}</span>
        <RiskPill r={p.risk_level} score={p.risk_score} />
      </div>
      <div className="mt-3 flex items-center gap-2 text-sm text-ink-200">
        <Timer className="h-4 w-4 text-ink-400" />
        <span>
          Failure in <b className="tabular-nums text-ink-100">{ttfRange(p.ttf_lower_minutes, p.ttf_upper_minutes)}</b>
        </span>
        <span className="text-[11px] text-ink-500">{pct(p.interval_confidence)} range</span>
      </div>
      {m && (
        <div className="mt-3">
          <div className="mb-1 flex justify-between text-[11px] text-ink-400">
            <span>Failure DNA {m.pattern_id.split(":").pop()}</span>
            <span>
              {m.steps_matched}/{m.steps.length} steps · {pct(m.historical_failure_rate)} failed before
            </span>
          </div>
          <div className="flex gap-1">
            {m.steps.map((s, i) => (
              <div
                key={s + i}
                className="h-1.5 flex-1 rounded-full"
                style={{ background: i < m.steps_matched ? RISK_COLOR[p.risk_level] : "rgba(255,255,255,0.07)" }}
              />
            ))}
          </div>
        </div>
      )}
    </button>
  );
}

/** Horizontal time-to-failure ranges (conformal interval) with point estimate. */
export function TTFChart({ predictions, horizon }: { predictions: Prediction[]; horizon: number }) {
  const rows = predictions.filter((p) => p.ttf_lower_minutes != null && p.ttf_upper_minutes != null);
  const max = Math.max(horizon, ...rows.map((p) => p.ttf_upper_minutes ?? 0)) * 1.05;
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(f * max));
  return (
    <div>
      <div className="space-y-3">
        {rows.map((p) => {
          const lo = (p.ttf_lower_minutes! / max) * 100;
          const hi = (p.ttf_upper_minutes! / max) * 100;
          const pt = ((p.ttf_minutes ?? (p.ttf_lower_minutes! + p.ttf_upper_minutes!) / 2) / max) * 100;
          const color = RISK_COLOR[p.risk_level];
          return (
            <div key={p.prediction_id} className="grid grid-cols-[72px_1fr_88px] items-center gap-3">
              <span className="text-sm font-medium text-ink-200">{p.component}</span>
              <div className="relative h-7 rounded-lg bg-white/[0.03]">
                <div className="absolute inset-y-0 border-l border-dashed border-white/20" style={{ left: `${(horizon / max) * 100}%` }} />
                <div className="absolute top-1/2 h-3 -translate-y-1/2 rounded-full opacity-35" style={{ left: `${lo}%`, width: `${Math.max(1, hi - lo)}%`, background: color }} />
                <div className="absolute top-1/2 h-4 w-1 -translate-y-1/2 rounded-full" style={{ left: `${pt}%`, background: color }} />
              </div>
              <span className="text-right text-xs tabular-nums text-ink-300">{ttfRange(p.ttf_lower_minutes, p.ttf_upper_minutes)}</span>
            </div>
          );
        })}
      </div>
      <div className="mt-2 grid grid-cols-[72px_1fr_88px] gap-3">
        <span />
        <div className="relative h-4 text-[10px] text-ink-500">
          {ticks.map((t) => (
            <span key={t} className="absolute -translate-x-1/2" style={{ left: `${(t / max) * 100}%` }}>
              {t}m
            </span>
          ))}
        </div>
        <span className="text-right text-[10px] text-ink-500">┆ horizon {horizon}m</span>
      </div>
    </div>
  );
}
