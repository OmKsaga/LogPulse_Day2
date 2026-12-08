import clsx from "clsx";
import { AlertTriangle, Hourglass, Loader2 } from "lucide-react";
import type { ReactNode } from "react";
import type { UseQueryResult } from "@tanstack/react-query";
import { NotAvailableError } from "../api/client";
import { ARTIFACT_OWNER, type RiskLevel, type Severity, type Verdict } from "../api/types";
import { RISK_STYLE, SEVERITY_STYLE, VERDICT_LABEL, VERDICT_STYLE } from "../lib/format";

export function Card({ className, children, title, action, subtitle }: {
  className?: string; children: ReactNode; title?: ReactNode; action?: ReactNode; subtitle?: ReactNode;
}) {
  return (
    <section className={clsx("card fade-up", className)}>
      {(title || action) && (
        <header className="flex items-start justify-between gap-3 px-5 pt-4 pb-3">
          <div>
            {title && <h3 className="text-[14px] font-semibold text-ink-100">{title}</h3>}
            {subtitle && <p className="mt-0.5 text-xs text-ink-400">{subtitle}</p>}
          </div>
          {action}
        </header>
      )}
      <div className={clsx(title || action ? "px-5 pb-5" : "p-5")}>{children}</div>
    </section>
  );
}

export function PageHeader({ eyebrow, title, children, actions }: {
  eyebrow: string; title: string; children?: ReactNode; actions?: ReactNode;
}) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div className="max-w-3xl">
        <p className="label text-pulse-400">{eyebrow}</p>
        <h1 className="mt-1 text-[26px] font-semibold tracking-tight text-ink-100">{title}</h1>
        {children && <p className="mt-1.5 text-sm leading-6 text-ink-400">{children}</p>}
      </div>
      {actions && <div className="flex gap-2">{actions}</div>}
    </div>
  );
}

export function Stat({ label, value, hint, tone = "default", icon }: {
  label: string; value: ReactNode; hint?: ReactNode; tone?: "default" | "good" | "bad" | "warn" | "accent"; icon?: ReactNode;
}) {
  const toneCls = { default: "text-ink-100", good: "text-ok", bad: "text-crit", warn: "text-watch", accent: "text-pulse-400" }[tone];
  return (
    <div className="card card-pad fade-up">
      <div className="flex items-center justify-between">
        <span className="label">{label}</span>
        {icon && <span className="text-ink-500">{icon}</span>}
      </div>
      <div className={clsx("mt-2 text-[28px] font-semibold leading-none tracking-tight tabular-nums", toneCls)}>{value}</div>
      {hint && <div className="mt-2 text-xs text-ink-400">{hint}</div>}
    </div>
  );
}

export const SeverityPill = ({ s }: { s: Severity }) => <span className={clsx("chip", SEVERITY_STYLE[s])}>{s}</span>;
export const VerdictPill = ({ v }: { v: Verdict | undefined }) =>
  v ? <span className={clsx("chip", VERDICT_STYLE[v])}>{VERDICT_LABEL[v]}</span> : <span className="chip bg-white/5 text-ink-500">Not tried</span>;
export const RiskPill = ({ r, score }: { r: RiskLevel; score?: number }) => (
  <span className={clsx("chip", RISK_STYLE[r])}>{r}{score != null && ` · ${Math.round(score * 100)}%`}</span>
);

export function Spinner({ label = "Loading" }: { label?: string }) {
  return (
    <div className="flex items-center gap-2 py-10 justify-center text-sm text-ink-400">
      <Loader2 className="h-4 w-4 animate-spin" /> {label}…
    </div>
  );
}

export function Empty({ title, children, icon }: { title: string; children?: ReactNode; icon?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-white/10 px-6 py-10 text-center">
      <div className="mb-3 rounded-full bg-white/5 p-3 text-ink-400">{icon ?? <Hourglass className="h-5 w-5" />}</div>
      <p className="text-sm font-medium text-ink-200">{title}</p>
      {children && <p className="mt-1 max-w-md text-xs leading-5 text-ink-400">{children}</p>}
    </div>
  );
}

/** Renders loading / not-delivered-yet / error states for a query, else children(data). */
export function Gate<T>({ q, artifact, children, emptyText }: {
  q: UseQueryResult<T, unknown>; artifact: keyof typeof ARTIFACT_OWNER; children: (data: T) => ReactNode; emptyText?: string;
}) {
  if (q.isLoading) return <Spinner />;
  if (q.error instanceof NotAvailableError)
    return (
      <Empty title={`Waiting for ${artifact.replace("_", " ")}`}>
        Produced by <span className="text-ink-200">{ARTIFACT_OWNER[artifact]}</span>. It appears here as soon as the file
        exists, or switch to <span className="text-pulse-400">Demo data</span> in the top bar.
      </Empty>
    );
  if (q.error)
    return (
      <Empty title="Could not load data" icon={<AlertTriangle className="h-5 w-5 text-crit" />}>
        {String((q.error as Error).message)}
      </Empty>
    );
  const data = q.data as T;
  if (Array.isArray(data) && data.length === 0) return <Empty title={emptyText ?? `No ${artifact.replace("_", " ")} in this window`} />;
  return <>{children(data)}</>;
}

export function Bar({ value, color, className }: { value: number; color: string; className?: string }) {
  return (
    <div className={clsx("h-1.5 w-full overflow-hidden rounded-full bg-white/5", className)}>
      <div className="h-full rounded-full transition-all duration-500" style={{ width: `${Math.max(2, Math.min(100, value * 100))}%`, background: color }} />
    </div>
  );
}

export function Tabs<T extends string>({ value, onChange, options }: {
  value: T; onChange: (v: T) => void; options: { value: T; label: ReactNode }[];
}) {
  return (
    <div className="inline-flex rounded-xl border border-white/10 bg-white/[0.02] p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          onClick={() => onChange(o.value)}
          className={clsx(
            "rounded-[10px] px-3 py-1.5 text-xs font-medium transition-colors",
            value === o.value ? "bg-white/10 text-ink-100" : "text-ink-400 hover:text-ink-200",
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
