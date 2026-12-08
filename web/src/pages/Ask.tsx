import clsx from "clsx";
import { useEffect, useRef, useState } from "react";
import { ArrowUp, Bot, Sparkles, User } from "lucide-react";
import { useMutation } from "@tanstack/react-query";
import { ask, isAdvisorAnswer, NotAvailableError, type RoutedQuestion } from "../api/client";
import { useList } from "../api/hooks";
import type { AdvisorAnswer } from "../api/types";
import { CitedText } from "../components/evidence";
import { PageHeader } from "../components/ui";
import { useScope } from "../state/scope";

type Msg = { role: "user"; text: string } | { role: "bot"; answer: AdvisorAnswer | RoutedQuestion } | { role: "error"; text: string };

const AGENT_COLOR: Record<string, string> = { sentinel: "#60a5fa", skeptic: "#a78bfa", oracle: "#fbbf24", advisor: "#5eead4" };

function BotMessage({ a }: { a: AdvisorAnswer | RoutedQuestion }) {
  if (!isAdvisorAnswer(a))
    return (
      <div className="space-y-2 text-sm text-ink-200">
        <p>The Advisor routed this to: {a.agents.join(", ")}.</p>
        <p className="text-xs text-ink-400">{a.reason} (Full answers arrive with the Day 2 Q&A graph.)</p>
      </div>
    );
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-1.5">
        {a.agents_consulted.map((ag) => (
          <span key={ag} className="chip" style={{ background: `${AGENT_COLOR[ag]}1f`, color: AGENT_COLOR[ag] }}>{ag}</span>
        ))}
        {a.unsupported_claims_removed > 0 && <span className="chip bg-watch/15 text-watch">{a.unsupported_claims_removed} uncited claim(s) removed</span>}
      </div>
      <CitedText text={a.answer} className="text-[14px] leading-7 text-ink-100" />
      {a.recommendations.map((r) => (
        <div key={r.recommendation_id} className="rounded-xl border border-pulse-500/20 bg-pulse-500/[0.05] p-3">
          <div className="text-sm font-semibold text-pulse-300">{r.title}</div>
          <ol className="mt-1.5 list-decimal space-y-0.5 pl-5 text-[13px] text-ink-200">{r.steps.slice(0, 3).map((s, i) => <li key={i}>{s}</li>)}</ol>
        </div>
      ))}
    </div>
  );
}

export default function Ask() {
  const scope = useScope();
  const predictions = useList("predictions");
  const top = predictions.data?.[0]?.component ?? (scope.dataset === "bgl" ? "R03" : "nova-compute");
  const suggestions = [
    `Why is ${top} at risk and what should I do?`,
    "What will fail next?",
    "Which alerts were false alarms?",
    `What caused the ${top} incident?`,
  ];
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [input, setInput] = useState("");
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    end.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [msgs]);
  useEffect(() => {
    setMsgs([]);
  }, [scope.dataset, scope.source, scope.mode]);

  const m = useMutation({
    mutationFn: (q: string) => ask(scope, q),
    onSuccess: (answer) => setMsgs((x) => [...x, { role: "bot", answer }]),
    onError: (e) => setMsgs((x) => [...x, { role: "error", text: e instanceof NotAvailableError ? "The Advisor is not reachable. Start the API (Live) or switch to Demo data." : (e as Error).message }]),
  });
  const send = (q: string) => {
    if (!q.trim() || m.isPending) return;
    setMsgs((x) => [...x, { role: "user", text: q.trim() }]);
    setInput("");
    m.mutate(q.trim());
  };

  return (
    <>
      <PageHeader eyebrow="Advisor · natural-language Q&A" title="Ask LogPulse">
        Ask in plain English. The Advisor decides which agents to consult, answers only from their findings, and removes
        any sentence it cannot back with a real log line.
      </PageHeader>
      <div className="card mx-auto flex h-[68vh] max-w-4xl flex-col">
        <div className="flex-1 space-y-5 overflow-y-auto p-6">
          {msgs.length === 0 && (
            <div className="flex h-full flex-col items-center justify-center text-center">
              <div className="grid h-14 w-14 place-items-center rounded-2xl bg-gradient-to-br from-pulse-400/25 to-violet/25 ring-1 ring-pulse-400/30">
                <Sparkles className="h-6 w-6 text-pulse-300" />
              </div>
              <p className="mt-4 text-base font-medium text-ink-100">What do you want to know about {scope.dataset === "bgl" ? "the supercomputer" : "the cloud"}?</p>
              <div className="mt-5 grid w-full max-w-2xl gap-2 sm:grid-cols-2">
                {suggestions.map((s) => (
                  <button key={s} onClick={() => send(s)} className="rounded-xl border border-white/10 bg-white/[0.02] px-4 py-3 text-left text-sm text-ink-200 transition-colors hover:border-pulse-400/40 hover:bg-pulse-500/[0.05]">{s}</button>
                ))}
              </div>
            </div>
          )}
          {msgs.map((msg, i) => (
            <div key={i} className={clsx("flex gap-3 fade-up", msg.role === "user" && "flex-row-reverse")}>
              <div className={clsx("grid h-8 w-8 shrink-0 place-items-center rounded-full", msg.role === "user" ? "bg-white/10" : "bg-pulse-500/15")}>
                {msg.role === "user" ? <User className="h-4 w-4 text-ink-300" /> : <Bot className="h-4 w-4 text-pulse-300" />}
              </div>
              <div className={clsx("max-w-[80%] rounded-2xl px-4 py-3",
                msg.role === "user" ? "rounded-tr-sm bg-pulse-500/15 text-ink-100" : msg.role === "error" ? "rounded-tl-sm bg-crit/10 text-crit" : "rounded-tl-sm bg-white/[0.04]")}>
                {msg.role === "bot" ? <BotMessage a={msg.answer} /> : <p className="text-sm">{msg.text}</p>}
              </div>
            </div>
          ))}
          {m.isPending && (
            <div className="flex gap-3"><div className="grid h-8 w-8 place-items-center rounded-full bg-pulse-500/15"><Bot className="h-4 w-4 text-pulse-300" /></div>
              <div className="flex items-center gap-1 rounded-2xl bg-white/[0.04] px-4 py-3">{[0, 1, 2].map((d) => <span key={d} className="h-1.5 w-1.5 animate-bounce rounded-full bg-ink-400" style={{ animationDelay: `${d * 120}ms` }} />)}</div>
            </div>
          )}
          <div ref={end} />
        </div>
        <form onSubmit={(e) => { e.preventDefault(); send(input); }} className="border-t border-white/5 p-4">
          <div className="flex items-center gap-2 rounded-2xl border border-white/10 bg-ink-950/60 px-4 py-2 focus-within:border-pulse-400/50">
            <input value={input} onChange={(e) => setInput(e.target.value)} placeholder="e.g. Why is R03 at risk and what should I do?"
              className="flex-1 bg-transparent py-1.5 text-sm outline-none placeholder:text-ink-500" />
            <button type="submit" disabled={!input.trim() || m.isPending} className="grid h-8 w-8 place-items-center rounded-xl bg-pulse-500 text-ink-950 disabled:opacity-40">
              <ArrowUp className="h-4 w-4" />
            </button>
          </div>
        </form>
      </div>
    </>
  );
}
