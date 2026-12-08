import type {
  AdvisorAnswer,
  Dataset,
  ListArtifacts,
  ReplayFrame,
  RunSummary,
  SingleArtifacts,
  Source,
} from "./types";
import { redactDeep, redactText } from "../lib/redact";

/**
 * Two data modes:
 *  - "live": the FastAPI server (Person 4). Routes from person4_plan_day2.md Phase 2.
 *  - "demo": static fixtures in /public/demo/{source}/{dataset}/ built by scripts/p1_make_demo_data.py.
 *            Day 1 files are real pipeline output; Day 2 files are illustrative until teammates deliver.
 */
export type DataMode = "live" | "demo";

export interface Scope {
  dataset: Dataset;
  source: Source;
  mode: DataMode;
}

/** The artifact exists on neither the API nor disk yet (e.g. a teammate hasn't delivered it). */
export class NotAvailableError extends Error {
  constructor(public artifact: string, detail?: string) {
    super(detail ?? `${artifact} is not available yet`);
  }
}

const API = "/api";

async function getJson<T>(url: string, artifact: string): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, { headers: { Accept: "application/json" } });
  } catch {
    throw new NotAvailableError(artifact, "API is not reachable");
  }
  if (res.status === 404 || res.status === 405 || res.status === 422 || res.status === 501) {
    throw new NotAvailableError(artifact);
  }
  if (!res.ok) throw new Error(`${artifact}: HTTP ${res.status}`);
  const type = res.headers.get("content-type") ?? "";
  if (!type.includes("json")) throw new NotAvailableError(artifact); // Vite serves index.html for missing demo files
  return redactDeep((await res.json()) as T);
}

function demoUrl(scope: Scope, file: string) {
  return `/demo/${scope.source}/${scope.dataset}/${file}`;
}

export async function getList<K extends keyof ListArtifacts>(scope: Scope, name: K): Promise<ListArtifacts[K]> {
  if (scope.mode === "demo") return getJson(demoUrl(scope, `${name}.json`), name);
  const data = await getJson<ListArtifacts[K]>(`${API}/${scope.dataset}/${name}?source=${scope.source}`, name);
  return Array.isArray(data) ? data : ([] as unknown as ListArtifacts[K]);
}

export async function getSingle<K extends keyof SingleArtifacts>(scope: Scope, name: K): Promise<SingleArtifacts[K]> {
  if (scope.mode === "demo") return getJson(demoUrl(scope, `${name}.json`), name);
  return getJson(`${API}/${scope.dataset}/${name}?source=${scope.source}`, name);
}

export async function getReport(scope: Scope): Promise<string> {
  const url = scope.mode === "demo" ? demoUrl(scope, "report.md") : `${API}/${scope.dataset}/report?source=${scope.source}`;
  let res: Response;
  try {
    res = await fetch(url);
  } catch {
    throw new NotAvailableError("report");
  }
  const type = res.headers.get("content-type") ?? "";
  if (!res.ok || type.includes("text/html")) throw new NotAvailableError("report");
  return redactText(await res.text());
}

export function reportDownloadUrl(scope: Scope): string {
  return scope.mode === "demo"
    ? demoUrl(scope, "report.md")
    : `${API}/${scope.dataset}/report?source=${scope.source}&download=true`;
}

export async function apiHealth(): Promise<boolean> {
  try {
    const res = await fetch(`${API}/health`);
    return res.ok && (res.headers.get("content-type") ?? "").includes("json");
  } catch {
    return false;
  }
}

async function post<T>(url: string, body: unknown, artifact: string): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new NotAvailableError(artifact, "API is not reachable");
  }
  if (res.status === 404 || res.status === 501) throw new NotAvailableError(artifact);
  if (!res.ok) throw new Error(`${artifact}: HTTP ${res.status} ${await res.text()}`);
  return redactDeep((await res.json()) as T);
}

export function runPipeline(scope: Scope, start?: string, end?: string): Promise<RunSummary> {
  return post(`${API}/${scope.dataset}/run`, { source: scope.source, start, end }, "run");
}

export function replay(scope: Scope, incidentId?: string): Promise<ReplayFrame[]> {
  return post(`${API}/${scope.dataset}/replay`, { source: scope.source, incident_id: incidentId ?? null }, "replay");
}

/** Day 1 `/ask` returns a QuestionRoute ({agents, reason}); Day 2 returns AdvisorAnswer. Handle both. */
export interface RoutedQuestion {
  agents: string[];
  reason: string;
}

export async function ask(scope: Scope, question: string): Promise<AdvisorAnswer | RoutedQuestion> {
  if (scope.mode === "demo") {
    const answers = await getJson<AdvisorAnswer[]>(demoUrl(scope, "answers.json"), "answers");
    return bestDemoAnswer(answers, question);
  }
  return post(`${API}/${scope.dataset}/ask`, { source: scope.source, question }, "ask");
}

export function isAdvisorAnswer(x: AdvisorAnswer | RoutedQuestion): x is AdvisorAnswer {
  return "answer" in x;
}

function bestDemoAnswer(answers: AdvisorAnswer[], question: string): AdvisorAnswer {
  const words = new Set(question.toLowerCase().match(/[a-z0-9-]+/g) ?? []);
  let best = answers[0];
  let bestScore = -1;
  for (const a of answers) {
    const keys = a.question.toLowerCase().match(/[a-z0-9-]+/g) ?? [];
    const score = keys.filter((k) => k.length > 2 && words.has(k)).length;
    if (score > bestScore) {
      best = a;
      bestScore = score;
    }
  }
  return { ...best, question };
}
