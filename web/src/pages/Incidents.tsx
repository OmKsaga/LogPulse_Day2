import clsx from "clsx";
import { useEffect, useMemo, useState } from "react";
import { Crown, GitMerge } from "lucide-react";
import { useList } from "../api/hooks";
import type { CorrelatedIncident } from "../api/types";
import { EvidenceGraphView, GRAPH_LEGEND } from "../components/EvidenceGraphView";
import { EvidenceList } from "../components/evidence";
import { Card, Empty, Gate, PageHeader } from "../components/ui";
import { dateTime, minutes, pct, time, timeSec } from "../lib/format";
import { useScope } from "../state/scope";

const METHOD_LABEL = { lagged_xcorr: "lagged correlation", request_trace: "shared request id", co_occurrence: "co-occurrence" };
const KIND_DOT = { anomaly: "#f43f5e", log: "#7483a3", prediction: "#fbbf24", incident: "#f43f5e" };

function IncidentDetail({ inc }: { inc: CorrelatedIncident }) {
  const graphs = useList("evidence_graphs");
  const graph = graphs.data?.find((g) => g.incident_id === inc.incident_id);
  const root = inc.root_causes[0];
  return (
    <div className="space-y-4">
      {root && (
        <div className="card relative overflow-hidden p-5">
          <div className="pointer-events-none absolute -right-10 -top-10 h-40 w-40 rounded-full bg-pulse-400/10 blur-3xl" />
          <div className="flex items-center gap-2 label text-pulse-400"><Crown className="h-3.5 w-3.5" /> Most likely root cause</div>
          <div className="mt-2 flex flex-wrap items-baseline gap-3">
            <span className="text-3xl font-semibold tracking-tight text-ink-100">{root.component}</span>
            <span className="text-sm text-ink-400">score {root.score.toFixed(2)}{root.template_id && <> · template <span className="mono">{root.template_id}</span></>}</span>
          </div>
          <p className="mt-2 max-w-3xl text-sm leading-6 text-ink-200">{root.explanation}</p>
          <div className="mt-4 space-y-2">
            {inc.root_causes.map((r, i) => (
              <div key={r.component} className="grid grid-cols-[24px_80px_1fr_44px] items-center gap-3 text-sm">
                <span className="text-ink-500">#{i + 1}</span>
                <span className="font-medium text-ink-200">{r.component}</span>
                <div className="h-2 rounded-full bg-white/5"><div className="h-full rounded-full bg-gradient-to-r from-pulse-600 to-pulse-300" style={{ width: `${r.score * 100}%` }} /></div>
                <span className="text-right tabular-nums text-ink-300">{r.score.toFixed(2)}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      <Card title="Evidence graph" subtitle="From the forecast, through each component and anomaly, down to the log lines that prove it">
        {graph ? (
          <>
            <EvidenceGraphView graph={graph} />
            <div className="mt-3 flex flex-wrap gap-4">
              {GRAPH_LEGEND.map(([l, c]) => <span key={l} className="flex items-center gap-1.5 text-[11px] text-ink-400"><span className="h-2 w-2 rounded-sm" style={{ background: c }} />{l}</span>)}
            </div>
          </>
        ) : (
          <Gate q={graphs} artifact="evidence_graphs">{() => <Empty title="No evidence graph for this incident" />}</Gate>
        )}
      </Card>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title={<span className="flex items-center gap-2"><GitMerge className="h-4 w-4 text-pulse-400" /> How it spread</span>} subtitle="Correlation edges between components">
          {inc.edges.length ? (
            <ul className="space-y-2">
              {inc.edges.map((e, i) => (
                <li key={i} className="flex items-center gap-3 rounded-xl bg-white/[0.03] px-3 py-2 text-sm">
                  <span className="font-medium text-ink-100">{e.source}</span>
                  <span className="flex-1 border-t border-dashed border-pulse-400/40" />
                  <span className="text-[11px] text-ink-400">{minutes(e.lag_seconds)} · {pct(e.strength)} · {METHOD_LABEL[e.method]}</span>
                  <span className="flex-1 border-t border-dashed border-pulse-400/40" />
                  <span className="font-medium text-ink-100">{e.target}</span>
                </li>
              ))}
            </ul>
          ) : <Empty title="Single component, no spread" />}
          {root && root.evidence.length > 0 && <div className="mt-4"><EvidenceList refs={root.evidence} title={`Root-cause evidence on ${root.component}`} compact /></div>}
        </Card>
        <Card title="Timeline" subtitle="Anomalies and log lines in order">
          <div className="max-h-[460px] overflow-y-auto pl-1.5"><ol className="space-y-3 border-l border-white/10 pl-5">
            {inc.timeline.map((t, i) => (
              <li key={i} className="relative">
                <span className="absolute -left-[25px] top-1.5 h-2 w-2 rounded-full" style={{ background: KIND_DOT[t.kind] }} />
                <div className="text-[11px] text-ink-500"><span className="mono">{timeSec(t.timestamp)}</span> · {t.component} · {t.kind}</div>
                <div className={clsx("text-[13px] leading-5", t.kind === "log" ? "mono text-[11.5px] text-ink-400" : "text-ink-200")}>{t.label}</div>
              </li>
            ))}
          </ol></div>
        </Card>
      </div>
    </div>
  );
}

export default function Incidents() {
  const scope = useScope();
  const incidents = useList("incidents");
  const [sel, setSel] = useState<string | null>(null);
  const list = useMemo(
    () => (incidents.data ?? []).filter((i) => !scope.component || i.components.includes(scope.component)),
    [incidents.data, scope.component],
  );
  useEffect(() => {
    if (!list.find((i) => i.incident_id === sel)) setSel(list[0]?.incident_id ?? null);
  }, [list, sel]);
  const current = list.find((i) => i.incident_id === sel);

  return (
    <>
      <PageHeader eyebrow="Oracle · correlation" title="Root cause">
        Confirmed alerts that happen close together are grouped into one incident. The Oracle works out which component
        started it and how it spread, and keeps the log lines behind every step.
      </PageHeader>
      <Gate q={incidents} artifact="incidents" emptyText="No incidents: nothing was confirmed in this window">
        {() => (
          <div className="grid gap-4 xl:grid-cols-[300px_1fr]">
            <div className="space-y-2">
              {list.map((i) => (
                <button key={i.incident_id} onClick={() => setSel(i.incident_id)}
                  className={clsx("card w-full p-4 text-left transition-all", sel === i.incident_id ? "ring-2 ring-pulse-400/60" : "hover:border-white/15")}>
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-semibold text-ink-100">{i.root_causes[0]?.component ?? i.components[0]}</span>
                    <span className="text-[11px] text-ink-400">{i.anomaly_ids.length} anomalies</span>
                  </div>
                  <div className="mt-1 text-xs text-ink-400">{dateTime(i.start)} → {time(i.end)}</div>
                  <div className="mt-2 flex flex-wrap gap-1">
                    {i.components.slice(0, 6).map((c) => <span key={c} className="chip bg-white/5 text-ink-300">{c}</span>)}
                    {i.components.length > 6 && <span className="chip text-ink-500">+{i.components.length - 6}</span>}
                  </div>
                </button>
              ))}
            </div>
            {current ? <IncidentDetail inc={current} /> : <Empty title="Select an incident" />}
          </div>
        )}
      </Gate>
    </>
  );
}
