# Person 1 — Day 2 Plan: Web Dashboard, Replay, Evaluation Scorecard (+ CLI)

**Branch:** `person1` · **You own:** `logpulse/data/` (Day 1, keep), `logpulse/data/replay.py`, `logpulse/data/evaluate.py`, `logpulse/data/chaos.py`, **`web/`** (React dashboard, replaces the Streamlit `dashboard/`), **`logpulse/cli.py`** + `logpulse/__main__.py`, `tests/data/`, `tests/ui/`, `scripts/p1_*`, `notebooks/p1_*`
**Changed from Day 1:** you now also own the **web dashboard and the CLI** (the presentation layer). P4 keeps the API you read from. Your Day 1 data-and-evaluation role continues: replay engine, scorecard, demo scenario.
**Milestone:** M4 (complete multi-agent workflow; anomalies, predicted incident and risk; evidence and recommended actions; simple and intuitive dashboard). **Stretch:** interactive dashboard with service health and risk, evidence graph, NL query box, report view/download.

> ## Stack change: React web app instead of Streamlit
>
> The dashboard is now a real web app in **`web/`**, not Streamlit. The phases below still describe *what* each page shows;
> where they name a `dashboard/...py` file, use the `web/src/...` file from this table instead. Plotly/Streamlit helper
> signatures in the phases are superseded by the React components listed here.
>
> | Streamlit plan | Web app file | What it is |
> |---|---|---|
> | `dashboard/app.py`, `state.py` | `web/src/main.tsx`, `web/src/state/scope.tsx`, `web/src/components/Layout.tsx` | Router, sidebar, top bar (dataset · source · Live/Demo toggle · Run agents), global component filter |
> | `dashboard/api_client.py` | `web/src/api/client.ts`, `hooks.ts`, `types.ts` | Typed client for P4's routes; missing artifact → "Waiting for X, produced by Person N" |
> | `dashboard/components.py` | `web/src/components/ui.tsx`, `evidence.tsx`, `risk.tsx`, `EvidenceGraphView.tsx` | Cards, pills, gauge, forecast card, TTF chart, evidence list, citation chips, React Flow evidence graph |
> | `views/overview.py`, `workflow.py` | `web/src/pages/Overview.tsx`, `Workflow.tsx` | KPIs, health grid, anomaly chart; React Flow agent pipeline + route log |
> | `views/anomalies.py`, `incidents.py` | `web/src/pages/Anomalies.tsx`, `Incidents.tsx` | Skeptic trial view; root cause + evidence graph + timeline |
> | `views/predictions.py`, `recommendations.py` | `web/src/pages/Predictions.tsx`, `Recommendations.tsx` | Forecast cards, Failure DNA chain, TTF ranges; action cards |
> | `views/replay.py` | `web/src/pages/Replay.tsx` | Time-travel player, "predicted N minutes early" banner |
> | `views/ask.py`, `report.py` | `web/src/pages/Ask.tsx`, `Report.tsx` | NL chat; scorecard tiles + markdown report + download |
> | — | `scripts/p1_make_demo_data.py` → `web/public/demo/{source}/{dataset}/*.json` | Demo fixtures: Day 1 files are real, Day 2 files illustrative (labelled in the UI) until P2–P4 land |
>
> **Run locally:** `cd web && npm install && npm run dev` (http://localhost:5173), with `uvicorn logpulse.api.server:app --port 8000`
> running for Live mode (Vite proxies `/api` → :8000; override with `LOGPULSE_API_URL`). Production: `npm run build` → `web/dist/`.
>
> **Asks for Person 4 (API + Docker):**
> - Serve the built app: mount `web/dist` with FastAPI `StaticFiles(html=True)` at `/` (after the `/api` routes), or a small nginx stage in Docker. Replace the Streamlit service in `docker compose`.
> - Routes the web app calls that Day 1 lacks: `GET /api/{dataset}/{health|failure_patterns|evidence_graphs|replay|scorecard|demo_scenario|backtest_predictions}?source=`, `GET /api/{dataset}/report?source=` (text/markdown), `POST /api/{dataset}/replay` `{source, incident_id}`. Return 404 when a file does not exist yet; the UI shows a waiting state.
> - `POST /api/{dataset}/ask` should return `AdvisorAnswer` at D6 (the UI also handles the Day 1 `{agents, reason}` routing reply).

Read first: [person4_plan_day2.md](person4_plan_day2.md) **Phase 1 (Day 2 shared contracts)** and **Phase 2 (API routes)**; [architecture.md](architecture.md) §9.

---

## Your contracts at a glance

| You produce | Path (`outputs/{source}/{dataset}/…`) | Schema |
|---|---|---|
| Demo scenario | `demo_scenario.json` | `DemoScenario` (new, D0) |
| Replay frames | `replay.json` | `list[ReplayFrame]` (new, D0) |
| Scorecard | `scorecard.json` | `Scorecard` (new, D0) |
| Chaos test (stretch) | `chaos.json` | dict |
| Dashboard | `web/` (Vite + React + TypeScript; reads the API, or demo fixtures in `web/public/demo/`) | — |
| CLI | `python -m logpulse …` | — |

| You read | Owner | Arrives |
|---|---|---|
| `GET /api/{dataset}/{artifact}`, `/summary`, `/report`, `POST /run`, `/ask`, `/replay` | P4 | D1 (1:45); `/ask` real at D6 |
| `incidents.json`, `evidence_graphs.json` | P3 | D4 (4:15) |
| `predictions.json`, `health.json`, `failure_patterns.json` | P2 | D3/D5 (2:45/5:15) |
| `backtest_predictions.json` | P2 | D7 (6:30) |
| `recommendations.json`, `report.md` | P4 | D6 (5:30) |

### Day 2 handoffs (same table in every plan)

| ID | From → To | What | When |
|---|---|---|---|
| D0 | P4 → all | Day 2 contracts, config, state keys, stubs, `graph.run.save_outputs` on `integration_branch` | 0:45 |
| D1 | P4 → P1 | API serves every Day 2 artifact | 1:45 |
| **D2** | **P1 → P2, P3** | `evaluate.py` + `demo_scenario.json` (demo incident id) | **2:15** |
| D3 | P2 → P3 | `patterns.py`, `failure_patterns.json`, `predict_failures` v0 | 2:45 |
| D4 | P3 → P1, P4 | `run_oracle`, `incidents.json`, `evidence_graphs.json` | 4:15 |
| D5 | P2 → P1, P3, P4 | `predict_failures` v1, `component_health`, `predictions.json`, `health.json` | 5:15 |
| D6 | P4 → P1 | `recommendations.json`, `/ask`, `report.md` | 5:30 |
| D7 | P2 → P1 | `backtest_predictions.json` | 6:30 |
| D8 | all → P4 | Final pushes, merge into `integration_branch` | 7:30 |
| D9 | all | Demo rehearsal (**you drive the dashboard**) | 8:30 |

**Never wait idle:** every page renders from whatever files exist (Day 1 outputs are already there) and shows "waiting for <file> (Person N)" for the rest. Build pages against hand-made fixtures in `tests/ui/fixtures/` until real files arrive.

---

## Phase 1 — Dashboard skeleton and API client (0:00–1:00)

1. `git fetch origin && git checkout person1 && git merge origin/integration_branch`. After D0: merge again.
2. Replace P4's single-file Day 1 `dashboard/app.py` with a multi-page app (keep its useful helpers).

**Files:** `dashboard/app.py`, `dashboard/api_client.py`, `dashboard/state.py`, `dashboard/components.py`, `dashboard/views/__init__.py`

```python
# api_client.py
ARTIFACT_FILES: dict[str, tuple[str, type[BaseModel] | None]]   # same keys as P4's ARTIFACTS + SINGLE_ARTIFACTS

class LogPulseClient:
    def __init__(self, base_url: str = config.API_URL, timeout: float = 30.0)
    def available(self) -> bool                                           # GET /api/health
    def artifact(self, dataset: str, name: str, source: str) -> list | dict | None
    def models(self, dataset: str, name: str, source: str, model: type[M]) -> list[M]
    def one(self, dataset: str, name: str, source: str, model: type[M]) -> M | None
    def summary(self, dataset: str, source: str) -> dict
    def run(self, dataset: str, source: str, start: datetime | None = None, end: datetime | None = None) -> dict
    def ask(self, dataset: str, source: str, question: str) -> AdvisorAnswer
    def replay(self, dataset: str, source: str, incident_id: str | None = None) -> list[ReplayFrame]
    def report(self, dataset: str, source: str) -> str
    def events(self, event_ids: list[str], source: str) -> list[EvidenceRef]      # GET /api/events?ids=…
```

- Every getter tries the API first (`httpx`), then **falls back to reading `outputs/{source}/{dataset}/<file>`** with `load_models` / `load_json`, so the dashboard works without the API running. `run`/`ask`/`replay` without the API call the Python functions directly (`graph.run.run_monitoring`, `advisor.qa.answer_question`, `data.replay.run_replay`), imported inside the method.
- Cache reads with `st.cache_data(ttl=10)`.

```python
# state.py
@dataclass
class DashboardContext:
    dataset: str
    source: str
    client: LogPulseClient
def sidebar() -> DashboardContext            # dataset + source pickers, API status dot, "Run agents" button, LLM mode

# app.py
PAGES = [("Overview", "overview"), ("Agent workflow", "workflow"), ("Anomalies & verdicts", "anomalies"),
         ("Incidents & root cause", "incidents"), ("Predictions & risk", "predictions"),
         ("Recommendations", "recommendations"), ("Replay", "replay"), ("Ask LogPulse", "ask"),
         ("Report & scorecard", "report")]
# st.navigation over dashboard/views/<module>.py, each exposing render(ctx: DashboardContext) -> None
```

`components.py` (shared widgets every page uses):

```python
def evidence_table(refs: list[EvidenceRef], title: str = "Evidence") -> None        # redacted (llm.redact.redact_evidence)
def verdict_card(anomaly: Anomaly, trial: TrialResult | None) -> None
def risk_tile(health: ComponentHealth) -> None                                     # colored card: status, risk %, TTF range
def kpi_row(items: list[tuple[str, str, str | None]]) -> None                      # (label, value, delta)
def waiting(filename: str, owner: str) -> None                                     # "Waiting for predictions.json (Person 2)"
def ttf_interval_figure(predictions: list[Prediction]) -> go.Figure                # horizontal range bars, point marker
def evidence_graph_figure(graph: EvidenceGraph) -> go.Figure                       # networkx spring_layout + plotly scatter
def timeline_figure(events: list[TimelineEvent]) -> go.Figure
def risk_trend_figure(frames: list[ReplayFrame]) -> go.Figure
```

Colors (one palette everywhere): healthy/DISMISSED green, watch/NEEDS_MORE_EVIDENCE amber, at_risk orange, critical/CONFIRMED red.

Done when: `npm run dev` in `web/` shows 9 pages; each says what it is waiting for (Live) or shows demo data (Demo).

---

## Phase 2 — Evaluation and demo scenario → D2 (1:00–2:15)

**Files:** `logpulse/data/evaluate.py`, `logpulse/data/replay.py` (selection part)

```python
# evaluate.py
def evaluate_predictions(predictions: list[Prediction], incidents: pd.DataFrame,
                         horizon_minutes: int, min_level: RiskLevel = RiskLevel.MEDIUM) -> dict
def evaluate_trials(trials: list[TrialResult], anomalies: list[Anomaly], incidents: pd.DataFrame,
                    lookback_minutes: int) -> dict
def evaluate_intervals(predictions: list[Prediction], incidents: pd.DataFrame, horizon_minutes: int) -> dict
def build_scorecard(dataset: str, source: str) -> Scorecard          # writes scorecard.json

# replay.py
def select_demo_incident(dataset: str = "bgl", source: str = "sample", minutes_before: int = 60) -> DemoScenario
```

| Function | Input | Output dict keys |
|---|---|---|
| `evaluate_predictions` | predictions (risk ≥ `min_level`), **test-period** incidents | `n_predictions, true_positives, precision, recall, warned_share, median_lead_minutes, lead_minutes` — a prediction is a hit if an incident on the **same component** starts in `(as_of, as_of + horizon]`; recall/warned share = incidents with ≥ 1 hit before their start; lead = `start - first hitting as_of` |
| `evaluate_trials` | trials, anomalies, test incidents | `sentinel_only_false_alarms, after_skeptic_false_alarms, false_alarm_reduction, real_dismissed, real_alerts, total` — an anomaly is "real" if an incident on its component starts within `lookback` after `window_start` or overlaps it |
| `evaluate_intervals` | hitting predictions with TTF ranges | `coverage, n` — share where actual lead ∈ `[ttf_lower, ttf_upper]` |
| `build_scorecard` | `backtest_predictions.json` (else `predictions.json`), `anomalies.json`, `trials.json`, `incidents.parquet`, Day 1 `outputs/baselines.json` | `Scorecard`; `notes` say which inputs were missing |

`select_demo_incident` rules: a **test-period** incident (`start_ts >= train_end`) on BGL where (1) there is a CONFIRMED anomaly or an early-warning signal on the same component 15–45 min before `start_ts`, (2) no other incident on that component in the 60 min before; prefer the most `alert_count`. Fallback: the largest test incident. `replay_start = start - minutes_before`, `replay_end = start + 10 min`, `reason` explains the choice. Write `demo_scenario.json`. Ground truth is fine here: this is evaluation, not detection.

Tests (`tests/data/test_evaluate.py`): toy predictions/incidents → hand-computed precision, recall, lead; a prediction for the wrong component is not a hit; coverage 1.0 when every lead is inside its range.

Push and post **D2** (P2 tunes against `evaluate_predictions`; P3 tunes on the demo incident).

---

## Phase 3 — Overview and agent-workflow pages (2:15–3:15)

**Files:** `dashboard/views/overview.py`, `dashboard/views/workflow.py`

**Overview** (the landing page, judges see this first):
- KPI row: anomalies, confirmed, false alarms removed (%), incidents, highest risk (component + %), earliest predicted failure ("in 8–19 min").
- **Service health grid**: `risk_tile` per `ComponentHealth` (sorted critical → healthy), 4 per row. Click → `st.session_state["component"]` filters other pages.
- Event volume chart: `store.load_metrics` (event_count + error_count per 5 min for the top 5 components), vertical marker at `split.train_end`.
- Dataset profile collapsed (Day 1 `profile.json`).

**Agent workflow** (milestone: "show the complete multi-agent workflow"):
- Diagram (plotly or `graphviz_chart`): `Sentinel → Skeptic → Advisor route → (Sentinel retry) → Oracle → Advisor recommend`, each node labelled with its output count from the current files; the route actually taken (from `route_log.json`) highlighted.
- Route log table = "agent conversation": `at_node → next_node: reason`.
- "Run agents" button (sidebar) → `client.run(...)` with a spinner, then refresh.

---

## Phase 4 — Anomalies, incidents, root cause, evidence graph (3:15–4:30)

**Files:** `dashboard/views/anomalies.py`, `dashboard/views/incidents.py`

**Anomalies & verdicts**:
- Filters: category (error spikes / volume / unusual patterns / hardware trend / latency, same mapping as `cli.category_of`), component, verdict, severity.
- Table: window, component, category, observed vs typical, ERROR+FATAL in window, severity, Skeptic verdict (colored).
- Select a row → `verdict_card` (prosecution vs defense, checks with weights) + `evidence_table`.
- "False alarms removed" box: count + 3 examples of DISMISSED with the defense reason.
- Early-warning signals table with example evidence.

**Incidents & root cause** (P3 data from D4):
- Incident picker (start, components, #anomalies, top root cause).
- Root cause ranking: bar chart of `RootCause.score` + explanation + evidence.
- **Evidence graph** (stretch): `evidence_graph_figure(graph)` — root highlighted, edge labels for lags; hover shows the log line.
- Correlation edges table (`source → target`, lag, strength, method).
- Timeline: `timeline_figure(incident.timeline)`.

---

## Phase 5 — Predictions, risk and recommendations (4:30–5:30)

**Files:** `dashboard/views/predictions.py`, `dashboard/views/recommendations.py`

**Predictions & risk** (P2 data from D3/D5):
- "Weather forecast" strip: one card per prediction: component, risk % + level, **"failure in 8–19 min (90% range)"**, matched Failure DNA `3/5 steps`.
- `ttf_interval_figure(predictions)`: range bar per component, point estimate marker, horizon line.
- Matched pattern: steps as a horizontal chain (matched steps filled), `failure_rate`, `support`, step labels.
- "Why" = `prediction.explanation` + `evidence_table`.
- Failure DNA library (collapsed): `failure_patterns.json`.

**Recommendations** (P4 data from D6), milestone "why and what next":
- Card per `Recommendation`: title, target (prediction/incident), steps (numbered), expected impact, recovery minutes, risk, confidence bar, "requires human approval" badge, blocked reason in red if `blocked`.
- Rationale with `[event_id]` citations rendered as expandable evidence (`client.events(ids, source)` → `GET /api/events?ids=`).

---

## Phase 6 — Replay engine and time-travel page (5:30–6:30)

**File:** `logpulse/data/replay.py` (extend), `dashboard/views/replay.py`

```python
def iter_windows(dataset: str, source: str, start: datetime, end: datetime,
                 step: str | None = None) -> Iterator[tuple[datetime, datetime]]
def run_replay(dataset: str, source: str, incident_id: str | None = None, *,
               minutes_before: int = 60, minutes_after: int = 10, step: str | None = None,
               use_llm: bool = False) -> list[ReplayFrame]                 # writes replay.json
def main() -> None     # python -m logpulse.data.replay --dataset bgl --source sample [--incident-id ...]
```

| Function | Input | Output |
|---|---|---|
| `iter_windows` | range + step (default `REPLAY_STEP[dataset]`) | `(as_of - lookback, as_of)` for each `as_of` from `start + step` to `end` |
| `run_replay` | incident (default: `demo_scenario.json`) | one `ReplayFrame` per step |

`run_replay` per step: `state = build_monitoring_graph().invoke(initial_state(dataset, source, window_start, as_of))` with `LOGPULSE_LLM_MODE=off` unless `use_llm`; **do not** call `save_outputs` (replay must not overwrite the live files). Frame fields: ids by verdict, `predictions`, `top_component`/`top_risk`/`risk_level` from the highest-risk prediction, `minutes_to_incident = (as_of - incident_start)` in minutes, `incident_started = as_of >= incident_start`, `headline` e.g. `"T-15: R03 risk 72% (HIGH), failure in 8–19 min"` / `"T-32: error spike on R03 dismissed by Skeptic"` / `"T+0: incident started — predicted 15 min early"`.

Replay page: slider over frames (and a ▶ play button stepping every 1.5 s), headline banner, risk trend chart (`risk_trend_figure`), per-frame anomaly/verdict counts, current predictions, and at T-0 a big banner **"Predicted N minutes early"** (N = first frame with `risk_level >= MEDIUM` on the incident's component). Reads cached `replay.json`; "Recompute" button calls `client.replay`.

Tests (`tests/data/test_replay.py`): `iter_windows` step count and boundaries; `run_replay` on a stubbed graph returns frames with increasing `as_of` and correct `minutes_to_incident` sign.

---

## Phase 7 — Ask, report, scorecard pages and CLI commands (6:30–7:30)

**Files:** `dashboard/views/ask.py`, `dashboard/views/report.py`, `logpulse/cli.py`

**Ask LogPulse** (NL query, stretch): `st.chat_input`; suggested questions as buttons (*"Why is R03 at risk and what should I do?"*, *"Which alerts were false alarms?"*, *"What will fail next?"*, *"What caused the nova-compute incident?"*); answer via `client.ask` → show `agents_consulted`, answer text with citations expandable to evidence, attached recommendations, "unsupported claims removed: n".

**Report & scorecard**: `build_scorecard` result as KPI tiles vs baseline (lead time, warned share, precision/recall, false-alarm reduction, interval coverage, chaos caught); `st.markdown(client.report(...))` and `st.download_button("Download report.md", ...)`.

**CLI** (extend your `logpulse/cli.py`, same RecoverIT style):

| Command | Calls |
|---|---|
| `analyze` (change) | after streaming the graph, call P4's `graph.run.save_outputs` instead of writing files itself; print incidents, predictions and recommendations panels when present |
| `incidents` | incidents with top root causes and edges |
| `predict` | predictions (risk, TTF range, matched DNA) + health tiles as a table |
| `recommend` | recommendation cards |
| `replay [--incident-id]` | `run_replay`, print the headline per frame |
| `scorecard` | `build_scorecard`, table vs baseline |
| `report [--open]` | P4's `write_report`, print the path |
| `ask` (change) | P4's `qa.answer_question` (fallback: Day 1 behaviour) |
| `dashboard`, `api` | unchanged |

---

## Phase 8 — Chaos test (stretch), polish, final push → D8 (7:30–8:15)

**File:** `logpulse/data/chaos.py` (cut this first if short on time)

```python
def inject_precursor(events: pd.DataFrame, pattern_steps: list[str], at: datetime, component: str,
                     spacing_minutes: float = 5.0) -> pd.DataFrame
def run_chaos_test(dataset: str, source: str, n: int = 5, seed: int = 7) -> dict     # writes chaos.json
```

`inject_precursor` copies real lines of each step template (new `event_id`s `"{dataset}:chaos:{k}"`) onto a quiet component before `at`. `run_chaos_test` injects the top `n` Failure DNA patterns at random quiet times in the test period, runs P2's `match_patterns` + `predict_failures` (a control run without the injected lines at the same moment shows the catch is not luck), and reports `injected`, `caught` (risk ≥ MEDIUM before `at`) → `Scorecard.chaos_injected/chaos_caught`. Quiet = no ground-truth incident on that component from lookback before to horizon after `at`; reading ground truth for this is allowed (evaluation only, never fed to the agents).

Polish: page load < 3 s on sample (cache everything), empty states everywhere, the same component filter across pages, no raw IPs (always `redact_evidence`). `tests/ui/test_api_client.py`: file fallback works with the API down. Run `pytest tests/data tests/ui`, push, post the hash for D8. Then rehearse driving the demo with P4.

---

## Demo you drive (≤ 5 min)

Overview (health grid) → Replay: T-40 clear → T-32 spike dismissed (verdict card) → T-22 Failure DNA 2/5, risk 40% → T-15 4/5, "failure in 8–19 min", root cause + recommendation → T-0 "predicted N minutes early" → Ask: *"Why is R03 at risk and what should I do?"* → Report & scorecard → Download report.md.

## Day 2 definition of done (Person 1)

- [ ] 9-page web dashboard works with the API (Live) **and** with demo fixtures (Demo); `npm run build` is clean; `docker compose up` (P4) serves `web/dist`
- [ ] Shows the full agent workflow, anomalies + verdicts, incidents + root cause + evidence graph, predictions with risk and TTF ranges, recommendations with evidence, Q&A, report download
- [ ] `demo_scenario.json`, `replay.json`, `scorecard.json` produced; replay shows the early prediction
- [ ] CLI has `incidents`, `predict`, `recommend`, `replay`, `scorecard`, `report`
- [ ] Tests green; no leaky columns used outside `evaluate.py` / `select_demo_incident` / `chaos.py` (chaos reads ground-truth incidents only to pick quiet moments to inject into; evaluation, not detection)
