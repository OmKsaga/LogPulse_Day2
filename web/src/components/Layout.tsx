import clsx from "clsx";
import {
  Activity, BrainCircuit, CloudLightning, FileBarChart, GitBranch, LayoutDashboard, MessageSquareText,
  Network, Play, PlayCircle, ShieldCheck, Wrench,
} from "lucide-react";
import { useState, type ReactNode } from "react";
import { NavLink, useLocation } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { apiHealth, runPipeline } from "../api/client";
import type { Dataset, Source } from "../api/types";
import { useScope } from "../state/scope";
import { Tabs } from "./ui";

export const NAV = [
  { to: "/", label: "Overview", icon: LayoutDashboard, hint: "Service health & risk" },
  { to: "/workflow", label: "Agent workflow", icon: GitBranch, hint: "How the 4 agents decided" },
  { to: "/anomalies", label: "Anomalies", icon: Activity, hint: "Spikes, patterns & verdicts" },
  { to: "/incidents", label: "Root cause", icon: Network, hint: "Incidents & evidence graph" },
  { to: "/predictions", label: "Forecast", icon: CloudLightning, hint: "Risk & time to failure" },
  { to: "/recommendations", label: "Actions", icon: Wrench, hint: "What to do next" },
  { to: "/replay", label: "Replay", icon: PlayCircle, hint: "Time-travel a real failure" },
  { to: "/ask", label: "Ask LogPulse", icon: MessageSquareText, hint: "Natural-language Q&A" },
  { to: "/report", label: "Report", icon: FileBarChart, hint: "Scorecard & download" },
];

function Logo() {
  return (
    <div className="flex items-center gap-2.5 px-2">
      <div className="relative grid h-9 w-9 place-items-center rounded-xl bg-gradient-to-br from-pulse-400/25 to-violet/20 ring-1 ring-pulse-400/30">
        <svg viewBox="0 0 32 32" className="h-5 w-5">
          <path d="M3 17h6l3-8 5 15 3-9h9" fill="none" stroke="#5eead4" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </div>
      <div className="leading-tight">
        <div className="text-[15px] font-semibold tracking-tight text-ink-100">LogPulse</div>
        <div className="text-[10.5px] text-ink-400">Predictive Incident Intelligence</div>
      </div>
    </div>
  );
}

function Sidebar() {
  return (
    <aside className="sticky top-0 hidden h-screen w-[240px] shrink-0 flex-col border-r border-white/[0.05] bg-ink-950/60 px-3 py-5 backdrop-blur lg:flex">
      <Logo />
      <nav className="mt-7 flex flex-col gap-0.5">
        {NAV.map(({ to, label, icon: Icon, hint }) => (
          <NavLink
            key={to}
            to={to}
            end={to === "/"}
            className={({ isActive }) =>
              clsx(
                "group flex items-center gap-3 rounded-xl px-3 py-2 transition-colors",
                isActive ? "bg-white/[0.07] text-ink-100" : "text-ink-400 hover:bg-white/[0.03] hover:text-ink-200",
              )
            }
          >
            {({ isActive }) => (
              <>
                <Icon className={clsx("h-[18px] w-[18px]", isActive ? "text-pulse-400" : "text-ink-500 group-hover:text-ink-300")} />
                <span className="flex flex-col leading-tight">
                  <span className="text-[13px] font-medium">{label}</span>
                  <span className="text-[10.5px] text-ink-500">{hint}</span>
                </span>
              </>
            )}
          </NavLink>
        ))}
      </nav>
      <div className="mt-auto rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
        <div className="label mb-2">Agents</div>
        {[
          ["Sentinel", "detects", "#60a5fa", ShieldCheck],
          ["Skeptic", "challenges", "#a78bfa", BrainCircuit],
          ["Oracle", "correlates & predicts", "#fbbf24", Network],
          ["Advisor", "routes & recommends", "#5eead4", Wrench],
        ].map(([name, role, color]) => (
          <div key={name as string} className="flex items-center gap-2 py-0.5 text-xs">
            <span className="h-1.5 w-1.5 rounded-full" style={{ background: color as string }} />
            <span className="text-ink-200">{name as string}</span>
            <span className="text-ink-500">{role as string}</span>
          </div>
        ))}
      </div>
    </aside>
  );
}

function MobileNav() {
  return (
    <nav className="flex gap-1 overflow-x-auto border-b border-white/[0.05] px-4 py-2 lg:hidden">
      {NAV.map(({ to, label, icon: Icon }) => (
        <NavLink
          key={to}
          to={to}
          end={to === "/"}
          className={({ isActive }) =>
            clsx("flex shrink-0 items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs", isActive ? "bg-white/10 text-ink-100" : "text-ink-400")
          }
        >
          <Icon className="h-3.5 w-3.5" /> {label}
        </NavLink>
      ))}
    </nav>
  );
}

function TopBar() {
  const scope = useScope();
  const qc = useQueryClient();
  const health = useQuery({ queryKey: ["api-health"], queryFn: apiHealth, refetchInterval: 15_000 });
  const [lastRun, setLastRun] = useState<string | null>(null);
  const run = useMutation({
    mutationFn: () => runPipeline(scope),
    onSuccess: (s) => {
      setLastRun(`${s.anomalies} anomalies · ${s.confirmed} confirmed · ${s.predictions} predictions`);
      qc.invalidateQueries();
    },
    onError: (e) => setLastRun(`Run failed: ${(e as Error).message}`),
  });
  const online = health.data === true;

  return (
    <div className="sticky top-0 z-20 border-b border-white/[0.05] bg-ink-950/70 backdrop-blur-xl">
      <div className="flex flex-wrap items-center gap-3 px-4 py-3 sm:px-8">
        <Tabs<Dataset>
          value={scope.dataset}
          onChange={scope.setDataset}
          options={[{ value: "bgl", label: "BGL · supercomputer" }, { value: "openstack", label: "OpenStack · cloud" }]}
        />
        <Tabs<Source>
          value={scope.source}
          onChange={scope.setSource}
          options={[{ value: "sample", label: "Sample week" }, { value: "full", label: "Full dataset" }]}
        />
        {scope.component && (
          <button onClick={() => scope.setComponent(null)} className="chip bg-pulse-500/15 text-pulse-300 ring-1 ring-pulse-500/30">
            Component: {scope.component} ✕
          </button>
        )}
        <div className="ml-auto flex items-center gap-3">
          <Tabs
            value={scope.mode}
            onChange={scope.setMode}
            options={[{ value: "live", label: "Live API" }, { value: "demo", label: "Demo data" }]}
          />
          <span className="flex items-center gap-1.5 text-xs text-ink-400" title="FastAPI server (Person 4)">
            <span className={clsx("h-2 w-2 rounded-full", online ? "bg-ok" : "bg-ink-500")} />
            API {online ? "online" : "offline"}
          </span>
          <button
            className="btn-primary"
            disabled={!online || scope.mode !== "live" || run.isPending}
            onClick={() => run.mutate()}
            title={scope.mode !== "live" ? "Switch to Live API to run the agents" : "Run Sentinel → Skeptic → Oracle → Advisor"}
          >
            <Play className={clsx("h-4 w-4", run.isPending && "animate-pulse")} />
            {run.isPending ? "Agents running…" : "Run agents"}
          </button>
        </div>
      </div>
      {scope.mode === "demo" && (
        <div className="border-t border-watch/10 bg-watch/[0.06] px-4 py-1.5 text-[11.5px] text-watch/90 sm:px-8">
          Demo data: anomalies, verdicts and early warnings are real Day 1 pipeline output. Incidents, forecasts, actions,
          replay and scorecard are illustrative until Persons 2–4 deliver them (switch to Live API then).
        </div>
      )}
      {lastRun && <div className="border-t border-white/5 px-4 py-1.5 text-xs text-ink-300 sm:px-8">{lastRun}</div>}
    </div>
  );
}

export function Layout({ children }: { children: ReactNode }) {
  const { pathname } = useLocation();
  return (
    <div className="flex min-h-full">
      <Sidebar />
      <div className="min-w-0 flex-1">
        <TopBar />
        <MobileNav />
        <main key={pathname} className="mx-auto max-w-[1400px] px-4 py-7 sm:px-8">
          {children}
        </main>
      </div>
    </div>
  );
}
