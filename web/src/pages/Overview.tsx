import { useMemo } from "react";
import { Link } from "react-router-dom";
import { Activity, ArrowRight, Filter, ShieldAlert, ShieldCheck, Timer } from "lucide-react";
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useList, useSingle } from "../api/hooks";
import type { Anomaly, TrialResult } from "../api/types";
import { HealthTile, ForecastCard } from "../components/risk";
import { Card, Empty, Gate, PageHeader, Stat } from "../components/ui";
import { CATEGORY_COLOR, CATEGORY_LABEL, STATUS_ORDER, categoryOf, compact, pct, time, ttfRange, type Category } from "../lib/format";
import { useScope } from "../state/scope";

function useVerdicts(trials: TrialResult[] | undefined) {
  return useMemo(() => new Map((trials ?? []).map((t) => [t.anomaly_id, t])), [trials]);
}

function AnomalyTimeline({ anomalies }: { anomalies: Anomaly[] }) {
  const data = useMemo(() => {
    const bucket = new Map<number, Record<string, number>>();
    const step = 30 * 60 * 1000;
    for (const a of anomalies) {
      const t = Math.floor(new Date(a.window_start).getTime() / step) * step;
      const row = bucket.get(t) ?? {};
      const c = categoryOf(a);
      row[c] = (row[c] ?? 0) + 1;
      bucket.set(t, row);
    }
    return [...bucket.entries()].sort((a, b) => a[0] - b[0]).map(([t, row]) => ({ t, ...row }));
  }, [anomalies]);
  const cats = Object.keys(CATEGORY_LABEL) as Category[];
  return (
    <ResponsiveContainer width="100%" height={220}>
      <AreaChart data={data} margin={{ left: -18, right: 6, top: 6 }}>
        <defs>
          {cats.map((c) => (
            <linearGradient key={c} id={`g-${c}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={CATEGORY_COLOR[c]} stopOpacity={0.55} />
              <stop offset="100%" stopColor={CATEGORY_COLOR[c]} stopOpacity={0.02} />
            </linearGradient>
          ))}
        </defs>
        <CartesianGrid stroke="rgba(255,255,255,0.04)" vertical={false} />
        <XAxis dataKey="t" type="number" domain={["dataMin", "dataMax"]} tickFormatter={(t) => time(new Date(t).toISOString())}
          stroke="#4a5878" fontSize={11} tickLine={false} axisLine={false} />
        <YAxis stroke="#4a5878" fontSize={11} tickLine={false} axisLine={false} allowDecimals={false} />
        <Tooltip
          contentStyle={{ background: "#0e1524", border: "1px solid rgba(255,255,255,0.08)", borderRadius: 12, fontSize: 12 }}
          labelFormatter={(t) => time(new Date(Number(t)).toISOString(), true) + " UTC"}
          formatter={(v, n) => [v, CATEGORY_LABEL[n as Category]]}
        />
        {cats.map((c) => (
          <Area key={c} type="monotone" dataKey={c} stackId="1" stroke={CATEGORY_COLOR[c]} strokeWidth={1.5} fill={`url(#g-${c})`} />
        ))}
      </AreaChart>
    </ResponsiveContainer>
  );
}

export default function Overview() {
  const scope = useScope();
  const anomalies = useList("anomalies");
  const trials = useList("trials");
  const health = useList("health");
  const predictions = useList("predictions");
  const incidents = useList("incidents");
  const profile = useSingle("profile");
  const verdicts = useVerdicts(trials.data);

  const counts = useMemo(() => {
    const list = anomalies.data ?? [];
    let confirmed = 0, dismissed = 0;
    for (const a of list) {
      const v = verdicts.get(a.anomaly_id)?.verdict;
      if (v === "CONFIRMED") confirmed++;
      if (v === "DISMISSED") dismissed++;
    }
    return { total: list.length, confirmed, dismissed };
  }, [anomalies.data, verdicts]);

  const top = predictions.data?.[0];
  const earliest = useMemo(
    () => [...(predictions.data ?? [])].filter((p) => p.ttf_lower_minutes != null).sort((a, b) => a.ttf_lower_minutes! - b.ttf_lower_minutes!)[0],
    [predictions.data],
  );
  const tiles = useMemo(
    () => [...(health.data ?? [])].sort((a, b) => STATUS_ORDER.indexOf(a.status) - STATUS_ORDER.indexOf(b.status) || b.risk_score - a.risk_score),
    [health.data],
  );

  return (
    <>
      <PageHeader eyebrow={`${scope.dataset === "bgl" ? "Blue Gene/L supercomputer" : "OpenStack cloud"} · ${scope.source}`} title="Incident forecast">
        Four agents read the logs, put every alert on trial, connect what survives into incidents and forecast what fails
        next, with the log lines that prove it.
      </PageHeader>

      <div className="grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-6">
        <Stat label="Anomalies" value={counts.total} icon={<Activity className="h-4 w-4" />} hint="Sentinel detections" />
        <Stat label="Confirmed" value={counts.confirmed} tone="bad" icon={<ShieldAlert className="h-4 w-4" />} hint="survived the Skeptic" />
        <Stat label="False alarms removed" value={counts.total ? pct(counts.dismissed / counts.total) : "—"} tone="good"
          icon={<Filter className="h-4 w-4" />} hint={`${counts.dismissed} never reach a human`} />
        <Stat label="Incidents" value={incidents.data?.length ?? "—"} icon={<ShieldCheck className="h-4 w-4" />} hint="correlated by the Oracle" />
        <Stat label="Highest risk" value={top ? pct(top.risk_score) : "—"} tone={top && top.risk_score >= 0.66 ? "bad" : "warn"}
          hint={top ? `${top.component} · ${top.risk_level}` : "no forecast yet"} />
        <Stat label="Next failure" value={earliest ? (Math.round(earliest.ttf_lower_minutes!) <= 0 ? `≤ ${Math.round(earliest.ttf_upper_minutes!)}m` : `${Math.round(earliest.ttf_lower_minutes!)}m`) : "—"} tone="accent"
          icon={<Timer className="h-4 w-4" />} hint={earliest ? `${earliest.component}: ${ttfRange(earliest.ttf_lower_minutes, earliest.ttf_upper_minutes)}` : "no forecast yet"} />
      </div>

      <div className="mt-6">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-[15px] font-semibold text-ink-100">Service health</h2>
          <span className="text-xs text-ink-400">Click a component to focus every page on it</span>
        </div>
        <Gate q={health} artifact="health">
          {() => (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 2xl:grid-cols-4">
              {tiles.map((h) => (
                <HealthTile key={h.component} h={h} active={scope.component === h.component}
                  onClick={() => scope.setComponent(scope.component === h.component ? null : h.component)} />
              ))}
            </div>
          )}
        </Gate>
      </div>

      <div className="mt-6 grid grid-cols-1 gap-4 xl:grid-cols-[1.6fr_1fr]">
        <Card title="What the Sentinel saw" subtitle="Anomalies per 30 minutes, by kind" action={
          <Link to="/anomalies" className="flex items-center gap-1 text-xs text-pulse-400 hover:text-pulse-300">Inspect <ArrowRight className="h-3.5 w-3.5" /></Link>}>
          <Gate q={anomalies} artifact="anomalies">{(list) => <AnomalyTimeline anomalies={list} />}</Gate>
          <div className="mt-3 flex flex-wrap gap-3">
            {(Object.keys(CATEGORY_LABEL) as Category[]).map((c) => (
              <span key={c} className="flex items-center gap-1.5 text-[11px] text-ink-400">
                <span className="h-2 w-2 rounded-sm" style={{ background: CATEGORY_COLOR[c] }} /> {CATEGORY_LABEL[c]}
              </span>
            ))}
          </div>
        </Card>
        <Card title="Forecast" subtitle="Highest-risk components" action={
          <Link to="/predictions" className="flex items-center gap-1 text-xs text-pulse-400 hover:text-pulse-300">All forecasts <ArrowRight className="h-3.5 w-3.5" /></Link>}>
          <Gate q={predictions} artifact="predictions" emptyText="No component is forecast to fail">
            {(list) => <div className="space-y-3">{list.slice(0, 3).map((p) => <ForecastCard key={p.prediction_id} p={p} />)}</div>}
          </Gate>
        </Card>
      </div>

      <div className="mt-6">
        <Card title="Dataset" subtitle="What was loaded (Person 1 data layer)">
          {profile.data ? (
            <div className="grid grid-cols-2 gap-6 md:grid-cols-5">
              {[
                ["Log lines", compact(profile.data.n_events)],
                ["Days covered", profile.data.days],
                ["Components", profile.data.components.length],
                ["Ground-truth incidents", profile.data.incidents.total],
                ["Time range", `${profile.data.start.slice(0, 10)} → ${profile.data.end.slice(0, 10)}`],
              ].map(([k, v]) => (
                <div key={k as string}>
                  <div className="label">{k}</div>
                  <div className="mt-1 text-lg font-semibold text-ink-100 tabular-nums">{v}</div>
                </div>
              ))}
            </div>
          ) : (
            <Empty title="Profile not available">Run the data build (python -m logpulse build).</Empty>
          )}
        </Card>
      </div>
    </>
  );
}
