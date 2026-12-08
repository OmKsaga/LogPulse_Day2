import { useMemo } from "react";
import { Background, Controls, Handle, MarkerType, Position, ReactFlow, type Edge, type Node, type NodeProps } from "@xyflow/react";
import type { EvidenceGraph, GraphNode } from "../api/types";

const KIND_COLOR: Record<GraphNode["kind"], string> = {
  prediction: "#fbbf24",
  component: "#5eead4",
  anomaly: "#f43f5e",
  event: "#7483a3",
};
const SEV: Record<string, string> = { CRITICAL: "#f43f5e", HIGH: "#fb923c", MEDIUM: "#fbbf24", FATAL: "#f43f5e", ERROR: "#fb923c", WARNING: "#fbbf24" };

function GNode({ data }: NodeProps<Node<{ g: GraphNode }>>) {
  const g = data.g;
  const color = g.kind === "anomaly" || g.kind === "event" ? SEV[g.severity ?? ""] ?? KIND_COLOR[g.kind] : KIND_COLOR[g.kind];
  return (
    <div
      className="max-w-[220px] rounded-xl border bg-ink-900 px-3 py-2 text-left"
      style={{ borderColor: g.is_root ? color : `${color}55`, boxShadow: g.is_root ? `0 0 24px -6px ${color}` : undefined }}
      title={g.node_id}
    >
      <Handle type="target" position={Position.Right} className="!h-1.5 !w-1.5 !border-0" style={{ background: color }} />
      <Handle type="source" position={Position.Left} className="!h-1.5 !w-1.5 !border-0" style={{ background: color }} />
      <div className="text-[9.5px] font-semibold uppercase tracking-wider" style={{ color }}>
        {g.is_root ? "root cause" : g.kind}
      </div>
      <div className={g.kind === "event" ? "mono text-[10.5px] text-ink-300" : "text-[12px] font-medium text-ink-100"}>{g.label}</div>
    </div>
  );
}
const SEV_RANK: Record<string, number> = { CRITICAL: 0, FATAL: 0, HIGH: 1, ERROR: 1, MEDIUM: 2, WARNING: 2 };
const X = { prediction: 780, component: 520, anomaly: 260, event: 0 } as const;
const ROW = 70;

/**
 * Columns: forecast → components → anomalies → log lines. Edges point from evidence toward the claim.
 * Big incidents are pruned so the picture stays readable: the most connected components (root first),
 * the most severe anomalies per component, and one log line per anomaly; the rest fold into a "+N more" node.
 */
function layout(graph: EvidenceGraph, maxComponents: number, perComponent: number) {
  const byId = new Map(graph.nodes.map((n) => [n.node_id, n]));
  const adj = new Map<string, string[]>();
  for (const e of graph.edges) {
    adj.set(e.source, [...(adj.get(e.source) ?? []), e.target]);
    adj.set(e.target, [...(adj.get(e.target) ?? []), e.source]);
  }
  const of = (kind: GraphNode["kind"]) => graph.nodes.filter((n) => n.kind === kind);
  const neighbours = (id: string, kind: GraphNode["kind"]) => (adj.get(id) ?? []).map((x) => byId.get(x)).filter((x): x is GraphNode => x?.kind === kind);

  const comps = of("component").sort((a, b) => Number(b.is_root) - Number(a.is_root) || (adj.get(b.node_id)?.length ?? 0) - (adj.get(a.node_id)?.length ?? 0));
  const shownComps = comps.slice(0, maxComponents);
  const keep = new Set<string>();
  const pos = new Map<string, { x: number; y: number }>();
  const extra: Node[] = [];
  const extraEdges: Edge[] = [];
  let y = 0;
  for (const c of shownComps) {
    const anoms = of("anomaly")
      .filter((a) => a.component === c.node_id.split(":").pop() || neighbours(c.node_id, "anomaly").includes(a))
      .sort((a, b) => Number(b.is_root) - Number(a.is_root) || (SEV_RANK[a.severity ?? ""] ?? 9) - (SEV_RANK[b.severity ?? ""] ?? 9));
    const shown = anoms.slice(0, perComponent);
    const rows = Math.max(1, shown.length + (anoms.length > shown.length ? 1 : 0));
    keep.add(c.node_id);
    pos.set(c.node_id, { x: X.component, y: y + ((rows - 1) * ROW) / 2 });
    shown.forEach((a, i) => {
      keep.add(a.node_id);
      pos.set(a.node_id, { x: X.anomaly, y: y + i * ROW });
      const ev = neighbours(a.node_id, "event")[0];
      if (ev && !keep.has(ev.node_id)) {
        keep.add(ev.node_id);
        pos.set(ev.node_id, { x: X.event, y: y + i * ROW });
      }
    });
    if (anoms.length > shown.length) {
      const id = `more:${c.node_id}`;
      extra.push({ id, type: "more", data: { n: anoms.length - shown.length }, position: { x: X.anomaly, y: y + shown.length * ROW + 8 } });
      extraEdges.push({ id: `e-${id}`, source: id, target: c.node_id, style: { stroke: "#4a5878", strokeDasharray: "3 4" } });
    }
    y += rows * ROW + 26;
  }
  const preds = of("prediction");
  preds.forEach((p, i) => {
    keep.add(p.node_id);
    pos.set(p.node_id, { x: X.prediction, y: Math.max(0, (y - 26) / 2 - ((preds.length - 1) * 90) / 2 + i * 90) });
  });
  const hidden = comps.length - shownComps.length;
  if (hidden > 0) extra.push({ id: "more:components", type: "more", data: { n: hidden, what: "components" }, position: { x: X.component, y } });

  const nodes: Node[] = [...graph.nodes.filter((n) => keep.has(n.node_id)).map((g) => ({ id: g.node_id, type: "g", data: { g }, position: pos.get(g.node_id)! })), ...extra];
  const edges: Edge[] = graph.edges
    .filter((ge) => keep.has(ge.source) && keep.has(ge.target))
    .map((ge, i) => {
      const color = ge.kind === "correlates" ? "#5eead4" : ge.kind === "predicts" ? "#fbbf24" : ge.kind === "evidence" ? "#4a5878" : "#f43f5e88";
      return {
        id: `e${i}`, source: ge.source, target: ge.target, label: ge.label || undefined, type: ge.kind === "correlates" ? "smoothstep" : "default",
        animated: ge.kind === "correlates" || ge.kind === "predicts",
        style: { stroke: color, strokeWidth: ge.kind === "correlates" ? 1 + ge.weight * 2 : 1 },
        markerEnd: { type: MarkerType.ArrowClosed, color, width: 14, height: 14 },
        labelStyle: { fill: "#a3afc8", fontSize: 10 }, labelBgStyle: { fill: "#0a101c" },
      } satisfies Edge;
    });
  return { nodes, edges: [...edges, ...extraEdges] };
}

function MoreNode({ data }: NodeProps<Node<{ n: number; what?: string }>>) {
  return (
    <div className="rounded-lg border border-dashed border-white/15 px-3 py-1.5 text-[11px] text-ink-400">
      <Handle type="source" position={Position.Left} className="!opacity-0" />
      +{data.n} more {data.what ?? "anomalies"}
    </div>
  );
}
const nodeTypes = { g: GNode, more: MoreNode };

export function EvidenceGraphView({ graph, height = 460, maxComponents = 6, perComponent = 3 }: {
  graph: EvidenceGraph; height?: number; maxComponents?: number; perComponent?: number;
}) {
  const { nodes, edges } = useMemo(() => layout(graph, maxComponents, perComponent), [graph, maxComponents, perComponent]);

  return (
    <div style={{ height }} className="rounded-xl border border-white/5 bg-ink-950/60">
      <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} zoomOnScroll={false} preventScrolling={false} fitView proOptions={{ hideAttribution: true }} minZoom={0.2}>
        <Background color="rgba(255,255,255,0.05)" gap={22} />
        <Controls showInteractive={false} position="bottom-right" />
      </ReactFlow>
    </div>
  );
}

export const GRAPH_LEGEND = [
  ["Forecast", KIND_COLOR.prediction],
  ["Component", KIND_COLOR.component],
  ["Anomaly", KIND_COLOR.anomaly],
  ["Log line", KIND_COLOR.event],
] as const;
