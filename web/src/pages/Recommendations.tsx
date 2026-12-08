import { useMemo } from "react";
import { Ban, Clock, ShieldCheck, Target, UserCheck } from "lucide-react";
import { useList } from "../api/hooks";
import { CitedText, EvidenceList } from "../components/evidence";
import { Bar, Gate, PageHeader, RiskPill } from "../components/ui";
import { pct } from "../lib/format";
import { useScope } from "../state/scope";

export default function Recommendations() {
  const scope = useScope();
  const recs = useList("recommendations");
  const predictions = useList("predictions");
  const byId = useMemo(() => new Map((predictions.data ?? []).map((p) => [p.prediction_id, p])), [predictions.data]);
  const list = useMemo(
    () => (recs.data ?? []).filter((r) => !scope.component || byId.get(r.target_id)?.component === scope.component || r.title.includes(scope.component)),
    [recs.data, scope.component, byId],
  );

  return (
    <>
      <PageHeader eyebrow="Advisor" title="What to do next">
        Actions grounded in the forecast and the root cause. Steps are written for a human operator, never as commands,
        and every action needs approval. Low-confidence actions are blocked until someone reviews them.
      </PageHeader>
      <Gate q={recs} artifact="recommendations" emptyText="No actions needed: nothing is forecast to fail">
        {() => (
          <div className="grid gap-5 xl:grid-cols-2">
            {list.map((r, idx) => {
              const pred = byId.get(r.target_id);
              return (
                <article key={r.recommendation_id} className="card fade-up overflow-hidden" style={{ animationDelay: `${idx * 60}ms` }}>
                  <div className="border-b border-white/5 bg-gradient-to-r from-pulse-500/[0.07] to-transparent px-5 py-4">
                    <div className="flex items-start justify-between gap-3">
                      <h3 className="text-[16px] font-semibold leading-snug text-ink-100">{r.title}</h3>
                      <RiskPill r={r.risk} />
                    </div>
                    <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-ink-400">
                      <span className="flex items-center gap-1"><Target className="h-3.5 w-3.5" />{pred ? `${pred.component} · risk ${pct(pred.risk_score)}` : r.target_id}</span>
                      {r.expected_recovery_minutes != null && <span className="flex items-center gap-1"><Clock className="h-3.5 w-3.5" />~{Math.round(r.expected_recovery_minutes)} min to recover</span>}
                      {r.requires_human_approval && <span className="flex items-center gap-1 text-watch"><UserCheck className="h-3.5 w-3.5" />Needs approval</span>}
                    </div>
                  </div>
                  <div className="space-y-4 px-5 py-4">
                    {r.blocked && (
                      <div className="flex items-start gap-2 rounded-xl border border-crit/25 bg-crit/[0.07] px-3 py-2 text-sm text-crit">
                        <Ban className="mt-0.5 h-4 w-4 shrink-0" /> Blocked: {r.blocked_reason}
                      </div>
                    )}
                    <ol className="space-y-2">
                      {r.steps.map((s, i) => (
                        <li key={i} className="flex gap-3 text-sm leading-6 text-ink-200">
                          <span className="grid h-6 w-6 shrink-0 place-items-center rounded-full bg-pulse-500/15 text-xs font-semibold text-pulse-300">{i + 1}</span>
                          {s}
                        </li>
                      ))}
                    </ol>
                    <div className="grid gap-3 sm:grid-cols-2">
                      <div className="rounded-xl bg-white/[0.03] p-3">
                        <div className="label mb-1 flex items-center gap-1.5"><ShieldCheck className="h-3.5 w-3.5" />Expected impact</div>
                        <p className="text-[13px] leading-5 text-ink-200">{r.expected_impact}</p>
                      </div>
                      <div className="rounded-xl bg-white/[0.03] p-3">
                        <div className="label mb-2">Confidence · {pct(r.confidence)}</div>
                        <Bar value={r.confidence} color={r.confidence >= 0.7 ? "#34d399" : r.confidence >= 0.5 ? "#fbbf24" : "#f43f5e"} />
                      </div>
                    </div>
                    <div>
                      <div className="label mb-1">Why</div>
                      <CitedText text={r.rationale} className="text-[13px] leading-6 text-ink-300" />
                    </div>
                    <EvidenceList refs={r.evidence} compact />
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </Gate>
    </>
  );
}
