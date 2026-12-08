import clsx from "clsx";
import { useEffect, useMemo, useState } from "react";
import { Dna, Info } from "lucide-react";
import { useList } from "../api/hooks";
import type { FailurePattern, Prediction } from "../api/types";
import { EvidenceList } from "../components/evidence";
import { ForecastCard, Gauge, TTFChart } from "../components/risk";
import { Card, Gate, PageHeader, RiskPill } from "../components/ui";
import { RISK_COLOR, pct, ttfRange } from "../lib/format";
import { useScope } from "../state/scope";

const HORIZON = { bgl: 60, openstack: 10 };

function PatternChain({ pattern, matched, color }: { pattern: FailurePattern | undefined; matched: number; color: string }) {
  if (!pattern) return null;
  return (
    <div className="space-y-2">
      {pattern.steps.map((s, i) => {
        const on = i < matched;
        return (
          <div key={s + i} className="flex items-start gap-3">
            <div className="flex flex-col items-center">
              <span className={clsx("grid h-6 w-6 place-items-center rounded-full text-[11px] font-semibold", on ? "text-ink-950" : "bg-white/5 text-ink-500")}
                style={on ? { background: color } : undefined}>{i + 1}</span>
              {i < pattern.steps.length - 1 && <span className="h-5 w-px" style={{ background: on ? color : "rgba(255,255,255,0.08)" }} />}
            </div>
            <div className={clsx("min-w-0 pt-0.5", !on && "opacity-50")}>
              <div className="mono break-words text-[11.5px] text-ink-200">{pattern.step_labels[i] ?? s}</div>
              <div className="text-[10.5px] text-ink-500">{s}{on ? " · seen" : " · not yet"}</div>
            </div>
          </div>
        );
      })}
      <div className="flex items-start gap-3">
        <span className="grid h-6 w-6 place-items-center rounded-full bg-crit/20 text-[11px] text-crit">!</span>
        <div className="pt-0.5 text-[12px] text-crit">Failure, historically {Math.round(pattern.median_lead_minutes)} min after the last step</div>
      </div>
    </div>
  );
}

function Detail({ p, patterns }: { p: Prediction; patterns: FailurePattern[] }) {
  const pattern = patterns.find((x) => x.pattern_id === p.matched_pattern?.pattern_id);
  const color = RISK_COLOR[p.risk_level];
  return (
    <div className="card card-pad space-y-5">
      <div className="flex flex-wrap items-center gap-4">
        <Gauge value={p.risk_score} size={96} />
        <div>
          <div className="flex items-center gap-2"><span className="text-2xl font-semibold text-ink-100">{p.component}</span><RiskPill r={p.risk_level} /></div>
          <div className="mt-1 text-sm text-ink-300">Expected failure in <b className="text-ink-100">{ttfRange(p.ttf_lower_minutes, p.ttf_upper_minutes)}</b>
            <span className="text-ink-500"> · {pct(p.interval_confidence)} confidence range</span></div>
        </div>
      </div>
      <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-4">
        <div className="label mb-1.5 flex items-center gap-1.5"><Info className="h-3.5 w-3.5" /> Why</div>
        <p className="text-sm leading-6 text-ink-200">{p.explanation}</p>
      </div>
      {p.matched_pattern && (
        <div>
          <div className="label mb-3 flex items-center gap-1.5"><Dna className="h-3.5 w-3.5" /> Failure DNA {p.matched_pattern.pattern_id.split(":").pop()} ·
            {" "}{p.matched_pattern.steps_matched}/{p.matched_pattern.steps.length} steps · {pct(p.matched_pattern.historical_failure_rate)} ended in failure · seen {p.matched_pattern.support}×</div>
          <PatternChain pattern={pattern} matched={p.matched_pattern.steps_matched} color={color} />
        </div>
      )}
      <EvidenceList refs={p.evidence} />
    </div>
  );
}

export default function Predictions() {
  const scope = useScope();
  const predictions = useList("predictions");
  const patterns = useList("failure_patterns");
  const [sel, setSel] = useState<string | null>(null);
  const list = useMemo(() => (predictions.data ?? []).filter((p) => !scope.component || p.component === scope.component), [predictions.data, scope.component]);
  useEffect(() => {
    if (!list.find((p) => p.prediction_id === sel)) setSel(list[0]?.prediction_id ?? null);
  }, [list, sel]);
  const current = list.find((p) => p.prediction_id === sel);

  return (
    <>
      <PageHeader eyebrow="Oracle · prediction" title="Failure forecast">
        Like a weather forecast for the system: how likely each component is to fail, and when, with a range that past
        cases fell inside 90% of the time. Every forecast names the precursor pattern it matched and the log lines it saw.
      </PageHeader>
      <Gate q={predictions} artifact="predictions" emptyText="No component is forecast to fail in this window">
        {() => (
          <>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
              {list.slice(0, 8).map((p) => <ForecastCard key={p.prediction_id} p={p} active={p.prediction_id === sel} onClick={() => setSel(p.prediction_id)} />)}
            </div>
            <Card className="mt-6" title="Time to failure" subtitle={`Point estimate and 90% range per component · dashed line = ${HORIZON[scope.dataset]}-minute horizon`}>
              <TTFChart predictions={list} horizon={HORIZON[scope.dataset]} />
            </Card>
            <div className="mt-6 grid gap-4 xl:grid-cols-[1.2fr_1fr]">
              {current && <Detail p={current} patterns={patterns.data ?? []} />}
              <Card title={<span className="flex items-center gap-2"><Dna className="h-4 w-4 text-violet" /> Failure DNA library</span>}
                subtitle="Precursor sequences mined from past failures (training period only)">
                <Gate q={patterns} artifact="failure_patterns">
                  {(ps) => (
                    <div className="space-y-3">
                      {ps.map((fp) => (
                        <div key={fp.pattern_id} className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
                          <div className="flex justify-between text-sm">
                            <span className="font-medium text-ink-100">{fp.pattern_id.split(":").pop()} · {fp.steps.length} steps</span>
                            <span className="text-ink-400">{pct(fp.failure_rate)} failed · lead {Math.round(fp.median_lead_minutes)}m</span>
                          </div>
                          <div className="mt-2 flex flex-wrap items-center gap-1">
                            {fp.steps.map((s, i) => (
                              <span key={s + i} className="flex items-center gap-1">
                                <span className="mono rounded-md bg-violet/10 px-1.5 py-0.5 text-[10.5px] text-violet" title={fp.step_labels[i]}>{s}</span>
                                {i < fp.steps.length - 1 && <span className="text-ink-600">→</span>}
                              </span>
                            ))}
                          </div>
                          <div className="mt-1.5 text-[11px] text-ink-500">seen before {fp.support} failures on {fp.components.join(", ")}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </Gate>
              </Card>
            </div>
          </>
        )}
      </Gate>
    </>
  );
}
