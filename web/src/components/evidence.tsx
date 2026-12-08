import clsx from "clsx";
import { FileText } from "lucide-react";
import type { EvidenceRef } from "../api/types";
import { LEVEL_COLOR, time, timeSec } from "../lib/format";

/** Real log lines behind a claim (already redacted by the backend / demo builder). */
export function EvidenceList({ refs, title = "Evidence", compact = false }: { refs: EvidenceRef[]; title?: string; compact?: boolean }) {
  if (!refs.length) return null;
  return (
    <div>
      <div className="mb-2 flex items-center gap-1.5 label">
        <FileText className="h-3.5 w-3.5" /> {title} <span className="text-ink-500">· {refs.length} log lines</span>
      </div>
      <ul className="divide-y divide-white/[0.04] overflow-hidden rounded-xl border border-white/[0.06] bg-ink-950/60">
        {refs.map((e) => (
          <li key={e.event_id} className={clsx("grid grid-cols-[auto_auto_1fr] items-baseline gap-x-3 px-3", compact ? "py-1.5" : "py-2")}>
            <span className="mono text-ink-500 tabular-nums">{compact ? time(e.timestamp) : timeSec(e.timestamp)}</span>
            <span className={clsx("mono font-semibold w-14", LEVEL_COLOR[e.level] ?? "text-ink-400")}>{e.level}</span>
            <span className="min-w-0">
              <span className="mono break-words text-ink-200">{e.snippet}</span>
              <span className="mono ml-2 text-[11px] text-ink-500">
                {e.component} · {e.event_id}
              </span>
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

/** Turn "[bgl:123]" citations inside text into small chips. */
export function CitedText({ text, className }: { text: string; className?: string }) {
  const parts = text.split(/(\[(?:bgl|openstack):[^\]]+\])/g);
  return (
    <p className={clsx("whitespace-pre-line", className)}>
      {parts.map((p, i) =>
        /^\[(bgl|openstack):/.test(p) ? (
          <span key={i} className="mono mx-0.5 rounded-md bg-pulse-500/10 px-1.5 py-0.5 text-[11px] text-pulse-300 ring-1 ring-pulse-500/20">
            {p.slice(1, -1)}
          </span>
        ) : (
          <span key={i}>{p}</span>
        ),
      )}
    </p>
  );
}
