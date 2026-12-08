import clsx from "clsx";
import { useEffect, useMemo, useState } from "react";
import { Pause, Play, RotateCcw, Siren, SkipBack, SkipForward } from "lucide-react";
import { Area, AreaChart, CartesianGrid, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { replay as runReplay } from "../api/client";
import { useList, useSingle } from "../api/hooks";
import type { ReplayFrame } from "../api/types";
import { Gauge } from "../components/risk";
import { Card, Gate, PageHeader, RiskPill } from "../components/ui";
import { RISK_COLOR, dateTime, pct, riskColor, time, ttfRange } from "../lib/format";
import { useScope } from "../state/scope";

const tLabel = (m: number) => (m >= 0 ? `T+${m}` : `T${m}`);

function Player({ frames, component }: { frames: ReplayFrame[]; component?: string }) {
  const [i, setI] = useState(0);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return;
    if (i >= frames.length - 1) {
      setPlaying(false);
      return;
    }
    const id = setTimeout(() => setI((x) => x + 1), 1500);
    return () => clearTimeout(id);
  }, [playing, i, frames.length]);

  const f = frames[i];
  const firstWarn = frames.find((x) => x.minutes_to_incident < 0 && x.predictions.some(
    (p) => p.component === component && p.risk_level !== "LOW",
  ));
  const firstRisk = firstWarn?.predictions.find((p) => p.component === component)?.risk_level;
  const pred = component ? f.predictions.find((p) => p.component === component) : f.predictions[0];
  const chart = frames.map((x) => ({ m: x.minutes_to_incident, risk: x.top_risk }));

  return (
    <>
      {/* headline banner */}
      <div className={clsx("card relative overflow-hidden p-6 transition-colors duration-700",
        f.incident_started ? "border-crit/40" : f.risk_level === "HIGH" ? "border-crit/25" : f.risk_level === "MEDIUM" ? "border-risk/25" : "border-ok/20")}>
        <div className="pointer-events-none absolute inset-0 opacity-30 transition-colors duration-700"
          style={{ background: `radial-gradient(600px 200px at 20% 0%, ${f.incident_started ? "#f43f5e" : riskColor(f.top_risk)}33, transparent)` }} />
        <div className="relative flex flex-wrap items-center gap-6">
          <div className="text-center">
            <div className="text-5xl font-semibold tabular-nums tracking-tight" style={{ color: f.incident_started ? "#f43f5e" : riskColor(f.top_risk) }}>{tLabel(f.minutes_to_incident)}</div>
            <div className="mt-1 text-xs text-ink-400">{time(f.as_of, true)} UTC</div>
          </div>
          <div className="min-w-0 flex-1">
            <div className="label">{f.incident_started ? "Incident" : "Forecast at this moment"}</div>
            <div className="mt-1 text-xl font-semibold leading-snug text-ink-100">{f.headline}</div>
          </div>
          <Gauge value={f.top_risk} size={110} />
        </div>
        {f.incident_started && firstWarn && (
          <div className="relative mt-5 flex items-center gap-3 rounded-xl border border-crit/30 bg-crit/10 px-4 py-3 fade-up">
            <Siren className="h-6 w-6 text-crit" />
            <div>
              <div className="text-lg font-semibold text-ink-100">Predicted {-firstWarn.minutes_to_incident} minutes early</div>
              <div className="text-xs text-ink-300">The forecast for {component} first turned {firstRisk} at {tLabel(firstWarn.minutes_to_incident)}.</div>
            </div>
          </div>
        )}
      </div>

      {/* controls */}
      <div className="card mt-4 p-4">
        <div className="flex items-center gap-3">
          <button className="btn-ghost px-2.5" onClick={() => { setPlaying(false); setI(0); }} title="Restart"><RotateCcw className="h-4 w-4" /></button>
          <button className="btn-ghost px-2.5" onClick={() => setI((x) => Math.max(0, x - 1))}><SkipBack className="h-4 w-4" /></button>
          <button className="btn-primary px-4" onClick={() => { if (i >= frames.length - 1) setI(0); setPlaying((p) => !p); }}>
            {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />} {playing ? "Pause" : "Play"}
          </button>
          <button className="btn-ghost px-2.5" onClick={() => setI((x) => Math.min(frames.length - 1, x + 1))}><SkipForward className="h-4 w-4" /></button>
          <input type="range" min={0} max={frames.length - 1} value={i} onChange={(e) => { setPlaying(false); setI(Number(e.target.value)); }}
            className="ml-2 flex-1 accent-pulse-400" />
        </div>
        <div className="mt-2 flex justify-between px-[150px] text-[10px] text-ink-500 max-md:hidden">
          {frames.map((x, k) => <button key={k} onClick={() => { setPlaying(false); setI(k); }} className={clsx(k === i && "text-pulse-300")}>{tLabel(x.minutes_to_incident)}</button>)}
        </div>
      </div>

      <div className="mt-4 grid gap-4 xl:grid-cols-[1.5fr_1fr]">
        <Card title="Risk over time" subtitle="Highest component risk at each step · red line = incident start">
          <ResponsiveContainer width="100%" height={240}>
            <AreaChart data={chart} margin={{ left: -16, right: 8, top: 8 }}>
              <defs>
                <linearGradient id="riskfill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#f43f5e" stopOpacity={0.45} />
                  <stop offset="100%" stopColor="#34d399" stopOpacity={0.02} />
                </linearGradient>
              </defs>
              <CartesianGrid stroke="rgba(255,255,255,0.04)" vertical={false} />
              <XAxis dataKey="m" tickFormatter={tLabel} stroke="#4a5878" fontSize={11} tickLine={false} axisLine={false} />
              <YAxis domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} stroke="#4a5878" fontSize={11} tickLine={false} axisLine={false} />
              <ReferenceLine y={0.66} stroke="#f43f5e" strokeDasharray="3 4" strokeOpacity={0.5} />
              <ReferenceLine y={0.33} stroke="#fb923c" strokeDasharray="3 4" strokeOpacity={0.5} />
              <ReferenceLine x={0} stroke="#f43f5e" strokeWidth={2} />
              <Tooltip contentStyle={{ background: "#0e1524", border: "1px solid rgba(255,255,255,0.08)", borderRadius: 12, fontSize: 12 }}
                labelFormatter={(m) => tLabel(Number(m))} formatter={(v) => [pct(Number(v)), "risk"]} />
              <Area type="monotone" dataKey="risk" stroke="#fb923c" strokeWidth={2.5} fill="url(#riskfill)" />
              <ReferenceDot x={f.minutes_to_incident} y={f.top_risk} r={6} fill={riskColor(f.top_risk)} stroke="#060a13" strokeWidth={2} />
            </AreaChart>
          </ResponsiveContainer>
        </Card>
        <Card title="At this moment" subtitle={`What the agents see on ${component ?? f.top_component ?? "this component"}, last 60 minutes`}>
          <div className="grid grid-cols-3 gap-3">
            {[["Anomalies", f.anomaly_ids.length, "text-info"], ["Confirmed", f.confirmed_ids.length, "text-crit"], ["Dismissed", f.dismissed_ids.length, "text-ok"]].map(([k, v, c]) => (
              <div key={k as string} className="rounded-xl bg-white/[0.03] p-3 text-center">
                <div className={clsx("text-2xl font-semibold tabular-nums", c as string)}>{v}</div>
                <div className="text-[11px] text-ink-400">{k}</div>
              </div>
            ))}
          </div>
          {pred ? (
            <div className="mt-4 rounded-xl border border-white/[0.06] p-4">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-ink-100">{pred.component}</span>
                <RiskPill r={pred.risk_level} score={pred.risk_score} />
              </div>
              <div className="mt-2 text-sm text-ink-300">Failure in <b className="text-ink-100">{ttfRange(pred.ttf_lower_minutes, pred.ttf_upper_minutes)}</b></div>
              {pred.matched_pattern && (
                <div className="mt-3 flex gap-1">
                  {pred.matched_pattern.steps.map((s, k) => (
                    <div key={s + k} className="h-2 flex-1 rounded-full" style={{ background: k < pred.matched_pattern!.steps_matched ? RISK_COLOR[pred.risk_level] : "rgba(255,255,255,0.07)" }} />
                  ))}
                </div>
              )}
              {pred.matched_pattern && <div className="mt-1 text-[11px] text-ink-500">Failure DNA {pred.matched_pattern.steps_matched}/{pred.matched_pattern.steps.length} steps matched</div>}
            </div>
          ) : (
            <div className="mt-4 rounded-xl border border-ok/20 bg-ok/[0.05] p-4 text-sm text-ok">Forecast clear: risk below 20%.</div>
          )}
        </Card>
      </div>
    </>
  );
}

export default function Replay() {
  const scope = useScope();
  const frames = useList("replay");
  const scenario = useSingle("demo_scenario");
  const qc = useQueryClient();
  const recompute = useMutation({
    mutationFn: () => runReplay(scope, scenario.data?.incident_id),
    onSuccess: (data) => qc.setQueryData([scope.mode, scope.source, scope.dataset, "replay"], data),
  });

  const key = useMemo(() => (frames.data ?? []).map((f) => f.as_of).join(), [frames.data]);
  return (
    <>
      <PageHeader eyebrow="Time-travel replay" title="Watch LogPulse call a real failure early"
        actions={scope.mode === "live" && (
          <button className="btn-ghost" disabled={recompute.isPending} onClick={() => recompute.mutate()}>
            <RotateCcw className={clsx("h-4 w-4", recompute.isPending && "animate-spin")} /> {recompute.isPending ? "Replaying…" : "Recompute replay"}
          </button>
        )}>
        {scenario.data
          ? <>Replaying the logs around incident <span className="mono text-ink-300">{scenario.data.incident_id}</span> on <b className="text-ink-200">{scenario.data.component}</b>,
              which really started at {dateTime(scenario.data.incident_start)}. {scenario.data.reason}</>
          : "The agents re-run step by step on historical logs, as if live, so you can see how early the forecast turned."}
      </PageHeader>
      <Gate q={frames} artifact="replay">{(list) => <Player key={key} frames={list} component={scenario.data?.component} />}</Gate>
    </>
  );
}
