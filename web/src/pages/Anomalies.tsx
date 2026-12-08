import clsx from "clsx";
import { useEffect, useMemo, useState } from "react";
import { Check, Gavel, Scale, Search, ShieldQuestion, X } from "lucide-react";
import { useList } from "../api/hooks";
import type { Anomaly, TrialResult, Verdict } from "../api/types";
import { EvidenceList } from "../components/evidence";
import { Card, Empty, Gate, PageHeader, SeverityPill, Tabs, VerdictPill } from "../components/ui";
import { CATEGORY_COLOR, CATEGORY_LABEL, categoryOf, num, pct, time, type Category } from "../lib/format";
import { useScope } from "../state/scope";

const CHECK_LABEL: Record<string, string> = {
  seasonality: "Daily pattern?",
  historical_precedent: "Seen before?",
  persistence: "Does it last?",
  corroboration: "Other signals agree?",
  known_benign: "Known harmless?",
};

function Trial({ a, t }: { a: Anomaly; t: TrialResult | undefined }) {
  const cat = categoryOf(a);
  return (
    <div className="space-y-5">
      <div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="chip" style={{ background: `${CATEGORY_COLOR[cat]}22`, color: CATEGORY_COLOR[cat] }}>{CATEGORY_LABEL[cat]}</span>
          <SeverityPill s={a.severity} />
          <VerdictPill v={t?.verdict} />
        </div>
        <h3 className="mt-3 text-lg font-semibold leading-snug text-ink-100">{a.summary}</h3>
        <div className="mt-1 mono text-ink-500">{a.anomaly_id}</div>
        <div className="mt-4 grid grid-cols-3 gap-3">
          {[["Observed", num(a.observed)], ["Typical", num(a.expected)], ["Score", num(a.score)]].map(([k, v]) => (
            <div key={k} className="rounded-xl bg-white/[0.03] p-3">
              <div className="label">{k}</div>
              <div className="mt-1 text-lg font-semibold tabular-nums">{v}</div>
            </div>
          ))}
        </div>
      </div>

      {t ? (
        <div className="rounded-2xl border border-violet/20 bg-violet/[0.04] p-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-semibold text-violet"><Gavel className="h-4 w-4" /> Skeptic trial</div>
            <span className="text-xs text-ink-400">confidence {pct(t.confidence)} · real-score {t.real_score.toFixed(2)}{t.llm_used && " · Gemini-written"}</span>
          </div>
          <p className="mt-2 text-sm italic leading-6 text-ink-200">{t.rationale}</p>
          <div className="mt-4 grid gap-3 sm:grid-cols-2">
            <div>
              <div className="label mb-1.5 text-crit">Prosecution · it is real</div>
              <ul className="space-y-1.5">{t.prosecution.map((p, i) => <li key={i} className="flex gap-2 text-[13px] leading-5 text-ink-200"><Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-crit" />{p}</li>)}</ul>
            </div>
            <div>
              <div className="label mb-1.5 text-ok">Defense · it is normal</div>
              <ul className="space-y-1.5">{t.defense.length ? t.defense.map((p, i) => <li key={i} className="flex gap-2 text-[13px] leading-5 text-ink-200"><X className="mt-0.5 h-3.5 w-3.5 shrink-0 text-ok" />{p}</li>) : <li className="text-xs text-ink-500">no arguments</li>}</ul>
            </div>
          </div>
          <div className="mt-4 space-y-1.5">
            {t.checks.map((c) => (
              <div key={c.name} className="grid grid-cols-[150px_70px_1fr] items-center gap-2 text-xs">
                <span className="text-ink-300">{CHECK_LABEL[c.name] ?? c.name}</span>
                <span className={clsx("chip justify-center", c.points_to_real ? "bg-crit/15 text-crit" : "bg-ok/15 text-ok")}>{c.points_to_real ? "real" : "normal"}</span>
                <div className="h-1.5 rounded-full bg-white/5"><div className="h-full rounded-full bg-violet/70" style={{ width: `${c.weight * 100 / 0.25}%`, maxWidth: "100%" }} /></div>
              </div>
            ))}
          </div>
        </div>
      ) : (
        <Empty title="Not tried by the Skeptic" icon={<ShieldQuestion className="h-5 w-5" />} />
      )}

      <EvidenceList refs={a.evidence} title="Evidence" />
    </div>
  );
}

export default function Anomalies() {
  const scope = useScope();
  const anomalies = useList("anomalies");
  const trials = useList("trials");
  const warnings = useList("early_warnings");
  const verdicts = useMemo(() => new Map((trials.data ?? []).map((t) => [t.anomaly_id, t])), [trials.data]);

  const [cat, setCat] = useState<Category | "all">("all");
  const [verdict, setVerdict] = useState<Verdict | "all">("all");
  const [q, setQ] = useState("");
  const [selected, setSelected] = useState<string | null>(null);

  const rank = { CONFIRMED: 0, NEEDS_MORE_EVIDENCE: 1, DISMISSED: 2 } as const;
  const sev = { CRITICAL: 0, HIGH: 1, MEDIUM: 2, LOW: 3 } as const;
  const filtered = useMemo(() => {
    const term = q.trim().toLowerCase();
    return (anomalies.data ?? [])
      .filter((a) => (cat === "all" || categoryOf(a) === cat)
        && (verdict === "all" || verdicts.get(a.anomaly_id)?.verdict === verdict)
        && (!scope.component || a.component === scope.component)
        && (!term || a.summary.toLowerCase().includes(term) || a.component.toLowerCase().includes(term)))
      .sort((a, b) => (rank[verdicts.get(a.anomaly_id)?.verdict ?? "DISMISSED"] - rank[verdicts.get(b.anomaly_id)?.verdict ?? "DISMISSED"])
        || sev[a.severity] - sev[b.severity] || b.score - a.score);
  }, [anomalies.data, cat, verdict, q, scope.component, verdicts]);

  useEffect(() => {
    if (!filtered.find((a) => a.anomaly_id === selected)) setSelected(filtered[0]?.anomaly_id ?? null);
  }, [filtered, selected]);

  const counts = useMemo(() => {
    const c: Record<string, number> = {};
    for (const a of anomalies.data ?? []) c[categoryOf(a)] = (c[categoryOf(a)] ?? 0) + 1;
    return c;
  }, [anomalies.data]);

  const current = filtered.find((a) => a.anomaly_id === selected);

  return (
    <>
      <PageHeader eyebrow="Sentinel + Skeptic" title="Unusual patterns & error spikes">
        Every anomaly the Sentinel raised, what kind it is, and whether it survived the Skeptic's trial. Select one to see
        the arguments and the exact log lines.
      </PageHeader>

      <div className="mb-4 flex flex-wrap items-center gap-2">
        <button onClick={() => setCat("all")} className={clsx("chip px-3 py-1 text-xs", cat === "all" ? "bg-white/10 text-ink-100" : "bg-white/[0.03] text-ink-400")}>
          All · {anomalies.data?.length ?? 0}
        </button>
        {(Object.keys(CATEGORY_LABEL) as Category[]).filter((c) => counts[c]).map((c) => (
          <button key={c} onClick={() => setCat(c)} className={clsx("chip px-3 py-1 text-xs ring-1", cat === c ? "ring-current" : "ring-transparent opacity-80 hover:opacity-100")}
            style={{ background: `${CATEGORY_COLOR[c]}1f`, color: CATEGORY_COLOR[c] }}>
            {CATEGORY_LABEL[c]}s · {counts[c]}
          </button>
        ))}
        <div className="ml-auto flex items-center gap-2">
          <Tabs value={verdict} onChange={setVerdict} options={[{ value: "all", label: "All" }, { value: "CONFIRMED", label: "Confirmed" },
            { value: "NEEDS_MORE_EVIDENCE", label: "Needs evidence" }, { value: "DISMISSED", label: "Dismissed" }]} />
          <label className="flex items-center gap-2 rounded-xl border border-white/10 bg-white/[0.02] px-3 py-1.5">
            <Search className="h-3.5 w-3.5 text-ink-500" />
            <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search…" className="w-32 bg-transparent text-xs outline-none placeholder:text-ink-500" />
          </label>
        </div>
      </div>

      <Gate q={anomalies} artifact="anomalies">
        {() => (
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-[1fr_1.1fr]">
            <div className="card max-h-[78vh] overflow-y-auto p-2">
              {filtered.length === 0 && <Empty title="Nothing matches these filters" />}
              {filtered.map((a) => {
                const t = verdicts.get(a.anomaly_id);
                const c = categoryOf(a);
                return (
                  <button key={a.anomaly_id} onClick={() => setSelected(a.anomaly_id)}
                    className={clsx("flex w-full items-start gap-3 rounded-xl px-3 py-2.5 text-left transition-colors",
                      selected === a.anomaly_id ? "bg-white/[0.07]" : "hover:bg-white/[0.03]")}>
                    <span className="mt-1.5 h-2 w-2 shrink-0 rounded-full" style={{ background: CATEGORY_COLOR[c] }} />
                    <span className="min-w-0 flex-1">
                      <span className="flex items-center gap-2 text-[13px] font-medium text-ink-100">
                        {a.component}<span className="text-ink-500 font-normal">{time(a.window_start, true)}</span>
                      </span>
                      <span className="block truncate text-xs text-ink-400">{a.summary}</span>
                    </span>
                    <span className="flex shrink-0 flex-col items-end gap-1">
                      <VerdictPill v={t?.verdict} />
                      <span className="text-[10px] text-ink-500">{a.severity}</span>
                    </span>
                  </button>
                );
              })}
            </div>
            <div className="card card-pad xl:sticky xl:top-24 xl:max-h-[78vh] xl:overflow-y-auto">
              {current ? <Trial a={current} t={verdicts.get(current.anomaly_id)} /> : <Empty title="Select an anomaly" />}
            </div>
          </div>
        )}
      </Gate>

      <Card className="mt-6" title={<span className="flex items-center gap-2"><Scale className="h-4 w-4 text-ok" /> Early-warning signals</span>}
        subtitle="Signals that showed up before past failures in the training period, with how early and how reliably">
        <Gate q={warnings} artifact="early_warnings" emptyText="No signal preceded enough past failures">
          {(list) => (
            <div className="grid gap-4 lg:grid-cols-2">
              {list.slice(0, 6).map((w) => (
                <div key={w.signal_id} className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-4">
                  <div className="text-sm font-medium text-ink-100">{w.description}</div>
                  <div className="mt-3 grid grid-cols-3 gap-2 text-center">
                    {[["Failures preceded", w.support], ["Precision", pct(w.precision)], ["Median lead", `${Math.round(w.median_lead_minutes)} min`]].map(([k, v]) => (
                      <div key={k as string} className="rounded-lg bg-white/[0.03] py-2">
                        <div className="text-base font-semibold tabular-nums text-ok">{v}</div>
                        <div className="text-[10.5px] text-ink-400">{k}</div>
                      </div>
                    ))}
                  </div>
                  {w.examples.length > 0 && <div className="mt-3"><EvidenceList refs={w.examples.slice(0, 2)} title="Example before a past failure" compact /></div>}
                </div>
              ))}
            </div>
          )}
        </Gate>
      </Card>
    </>
  );
}
