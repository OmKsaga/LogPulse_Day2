import { useMemo } from "react";
import { Background, Handle, MarkerType, Position, ReactFlow, type Edge, type Node, type NodeProps } from "@xyflow/react";
import { BrainCircuit, Network, Radar, Route, Wrench } from "lucide-react";
import { useList } from "../api/hooks";
import { Card, Gate, PageHeader } from "../components/ui";

type AgentData = { title: string; role: string; color: string; stat: string; sub: string; icon: typeof Radar; active: boolean };

function AgentNode({ data }: NodeProps<Node<AgentData>>) {
  const Icon = data.icon;
  return (
    <div
      className="w-[210px] rounded-2xl border bg-ink-900/95 p-3.5 shadow-xl transition-all"
      style={{ borderColor: data.active ? data.color : "rgba(255,255,255,0.08)", boxShadow: data.active ? `0 0 30px -10px ${data.color}` : undefined }}
    >
      <Handle type="target" position={Position.Left} className="!h-2 !w-2 !border-0" style={{ background: data.color }} />
      <Handle type="source" position={Position.Right} className="!h-2 !w-2 !border-0" style={{ background: data.color }} />
      <Handle type="target" position={Position.Bottom} id="b" className="!opacity-0" />
      <Handle type="source" position={Position.Top} id="t" className="!opacity-0" />
      <div className="flex items-center gap-2">
        <span className="grid h-8 w-8 place-items-center rounded-lg" style={{ background: `${data.color}22`, color: data.color }}>
          <Icon className="h-4 w-4" />
        </span>
        <div className="leading-tight">
          <div className="text-[13px] font-semibold text-ink-100">{data.title}</div>
          <div className="text-[10.5px] text-ink-400">{data.role}</div>
        </div>
      </div>
      <div className="mt-2.5 text-xl font-semibold tabular-nums text-ink-100">{data.stat}</div>
      <div className="text-[11px] text-ink-400">{data.sub}</div>
    </div>
  );
}

const nodeTypes = { agent: AgentNode };

export default function Workflow() {
  const anomalies = useList("anomalies");
  const trials = useList("trials");
  const route = useList("route_log");
  const incidents = useList("incidents");
  const predictions = useList("predictions");
  const recs = useList("recommendations");

  const v = useMemo(() => {
    const c = { CONFIRMED: 0, DISMISSED: 0, NEEDS_MORE_EVIDENCE: 0 };
    for (const t of trials.data ?? []) c[t.verdict]++;
    return c;
  }, [trials.data]);

  const routes = route.data ?? [];
  const retried = routes.some((r) => r.next_node === "sentinel");
  const reachedOracle = routes.some((r) => r.next_node === "oracle");

  const { nodes, edges } = useMemo(() => {
    const n: Node<AgentData>[] = [
      { id: "sentinel", type: "agent", position: { x: 0, y: 60 }, data: { title: "Sentinel", role: "Detects anomalies", color: "#60a5fa", icon: Radar,
        stat: `${anomalies.data?.length ?? "—"}`, sub: "anomalies with evidence", active: !!anomalies.data?.length } },
      { id: "skeptic", type: "agent", position: { x: 270, y: 60 }, data: { title: "Skeptic", role: "Puts each alert on trial", color: "#a78bfa", icon: BrainCircuit,
        stat: `${v.CONFIRMED} / ${v.DISMISSED}`, sub: "confirmed / dismissed", active: !!trials.data?.length } },
      { id: "advisor_route", type: "agent", position: { x: 540, y: 60 }, data: { title: "Advisor · router", role: "Decides what runs next", color: "#5eead4", icon: Route,
        stat: `${routes.length}`, sub: retried ? "decisions · asked Sentinel for more evidence" : "routing decisions", active: routes.length > 0 } },
      { id: "oracle", type: "agent", position: { x: 810, y: 0 }, data: { title: "Oracle", role: "Correlates & predicts", color: "#fbbf24", icon: Network,
        stat: `${incidents.data?.length ?? 0} · ${predictions.data?.length ?? 0}`, sub: "incidents · predictions", active: reachedOracle || !!incidents.data?.length } },
      { id: "advisor_recommend", type: "agent", position: { x: 1080, y: 0 }, data: { title: "Advisor · actions", role: "Recommends with citations", color: "#5eead4", icon: Wrench,
        stat: `${recs.data?.length ?? 0}`, sub: "recommendations", active: !!recs.data?.length } },
    ];
    const style = (on: boolean, color: string) => ({ stroke: on ? color : "rgba(255,255,255,0.15)", strokeWidth: on ? 2 : 1.2 });
    const e: Edge[] = [
      { id: "a", source: "sentinel", target: "skeptic", animated: true, style: style(true, "#60a5fa"), markerEnd: { type: MarkerType.ArrowClosed, color: "#60a5fa" }, label: "anomalies" },
      { id: "b", source: "skeptic", target: "advisor_route", animated: true, style: style(true, "#a78bfa"), markerEnd: { type: MarkerType.ArrowClosed, color: "#a78bfa" }, label: "verdicts" },
      { id: "c", source: "advisor_route", sourceHandle: "t", target: "sentinel", targetHandle: "b", type: "smoothstep", animated: retried,
        style: { ...style(retried, "#fbbf24"), strokeDasharray: "5 4" }, label: "needs more evidence → widen window", markerEnd: { type: MarkerType.ArrowClosed, color: retried ? "#fbbf24" : "#4a5878" } },
      { id: "d", source: "advisor_route", target: "oracle", animated: reachedOracle, style: style(reachedOracle, "#5eead4"), markerEnd: { type: MarkerType.ArrowClosed, color: "#5eead4" }, label: "confirmed" },
      { id: "e", source: "oracle", target: "advisor_recommend", animated: reachedOracle, style: style(reachedOracle, "#fbbf24"), markerEnd: { type: MarkerType.ArrowClosed, color: "#fbbf24" }, label: "incidents + forecasts" },
    ];
    for (const edge of e) {
      edge.labelStyle = { fill: "#a3afc8", fontSize: 11 };
      edge.labelBgStyle = { fill: "#0a101c" };
    }
    return { nodes: n, edges: e };
  }, [anomalies.data, trials.data, routes, incidents.data, predictions.data, recs.data, v, retried, reachedOracle]);

  return (
    <>
      <PageHeader eyebrow="LangGraph · monitoring graph" title="How the agents decided">
        Sentinel detects, the Skeptic challenges every alert, the Advisor routes (asking Sentinel to look further back
        when evidence is thin), the Oracle correlates and forecasts, and the Advisor turns it into actions.
      </PageHeader>

      <Card className="overflow-hidden" title="Agent pipeline" subtitle="Glowing agents produced output in this run; animated edges show the route taken">
        <div className="h-[340px] rounded-xl border border-white/5 bg-ink-950/60">
          <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} zoomOnScroll={false} preventScrolling={false} fitView fitViewOptions={{ padding: 0.15 }}
            proOptions={{ hideAttribution: true }} nodesDraggable={false} panOnScroll={false}>
            <Background color="rgba(255,255,255,0.05)" gap={22} />
          </ReactFlow>
        </div>
      </Card>

      <div className="mt-6 grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card title="Agent conversation" subtitle="Every routing decision, in order (route_log.json)">
          <Gate q={route} artifact="route_log">
            {(list) => (
              <ol className="relative space-y-4 border-l border-white/10 pl-5">
                {list.map((r, i) => (
                  <li key={i} className="fade-up relative" style={{ animationDelay: `${i * 80}ms` }}>
                    <span className="absolute -left-[26px] top-1 h-2.5 w-2.5 rounded-full bg-pulse-400 ring-4 ring-ink-900" />
                    <div className="text-xs text-ink-400">
                      <span className="font-medium text-pulse-300">{r.at_node}</span> → <span className="font-medium text-ink-200">{r.next_node}</span>
                    </div>
                    <div className="mt-1 rounded-xl rounded-tl-sm bg-white/[0.04] px-3 py-2 text-sm text-ink-200">{r.reason}</div>
                  </li>
                ))}
              </ol>
            )}
          </Gate>
        </Card>
        <Card title="Skeptic verdicts" subtitle="Why fewer alerts reach a human">
          <Gate q={trials} artifact="trials">
            {(list) => {
              const total = list.length || 1;
              return (
                <div className="space-y-4">
                  {([["CONFIRMED", "#f43f5e", "Real problem: goes to the Oracle"], ["NEEDS_MORE_EVIDENCE", "#fbbf24", "Sent back to the Sentinel to look further"],
                    ["DISMISSED", "#34d399", "Normal behaviour: never reaches a human"]] as const).map(([k, color, text]) => (
                    <div key={k}>
                      <div className="mb-1 flex justify-between text-sm">
                        <span className="text-ink-200">{text}</span>
                        <span className="tabular-nums text-ink-100">{v[k]}</span>
                      </div>
                      <div className="h-2 overflow-hidden rounded-full bg-white/5">
                        <div className="h-full rounded-full" style={{ width: `${(v[k] / total) * 100}%`, background: color }} />
                      </div>
                    </div>
                  ))}
                  <p className="pt-2 text-xs leading-5 text-ink-400">
                    Each trial runs five checks (daily pattern, seen before, persistence, corroboration, known-benign) and
                    weighs them into a verdict. Open any alert on the Anomalies page to read its trial.
                  </p>
                </div>
              );
            }}
          </Gate>
        </Card>
      </div>
    </>
  );
}
