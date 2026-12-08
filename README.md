# LogPulse

LogPulse analyzes historical Blue Gene/L (BGL) and OpenStack logs for anomalies, groups related signals into incidents, estimates failure risk, and presents evidence-backed recommendations. Explore the results in a React dashboard, through the FastAPI API, or from the Python CLI. The project supports a local demo with no API key and a live analysis workflow over processed logs.

## Quick start

### Docker

With Docker and Docker Compose 2.24 or later, run this from the repository root:

```powershell
docker compose up --build
```

Open the [dashboard](http://127.0.0.1:8000) or [interactive API docs](http://127.0.0.1:8000/docs). Choose **Demo** and **sample** to explore BGL or OpenStack immediately. The multi-stage image builds the React app with Node.js 22 and serves it alongside FastAPI on port 8000. Compose publishes the port on localhost and mounts `./data` and `./outputs` for Live mode. Gemini is off by default in the image. Use `docker compose logs api` to inspect startup and `docker compose down` to stop the service.

### React development server

Use Node.js 22. Run from the repository root:

```powershell
npm.cmd --prefix web ci
npm.cmd --prefix web run dev
```

Open [localhost:5173](http://localhost:5173). On macOS and Linux, use `npm` in place of `npm.cmd`. Vite proxies `/api` to `http://127.0.0.1:8000` by default. Set `LOGPULSE_API_URL` in the Vite process environment when using a different API address.

| Mode | Data and behavior |
| --- | --- |
| **Demo** | Reads checked-in files from `web/public/demo/sample/` for both datasets. Forecasts, replay, and scorecards are illustrative. Ask selects a bundled answer based on the question. |
| **Live** | Calls FastAPI for the selected dataset and source. Analysis, replay, and answers depend on available processed tables, artifacts, and models. Gemini is optional. |

The dashboard provides an overview with component health and anomaly trends, an agent workflow view, anomaly trials, incident timelines and evidence graphs, predictions with Failure DNA, recommendations, time-travel replay, Advisor Q&A, and a scorecard and downloadable report.

## Run Live analysis locally

Use Python 3.11 or 3.12. The following PowerShell commands install dependencies, extract the processed sample for both datasets, and validate the tables. On macOS and Linux, use `.venv/bin/python` and set environment variables with `export`.

```powershell
python -m venv .venv
$lp = ".\.venv\Scripts\python.exe"
& $lp -m pip install -r requirements.txt
if (!(Test-Path data/processed/sample/bgl/events.parquet) -or !(Test-Path data/processed/sample/openstack/events.parquet)) {
    New-Item -ItemType Directory -Force data/processed | Out-Null
    tar -xf logpulse_sample_H1.zip -C data/processed
}
$env:LOGPULSE_LLM_MODE = "off"
& $lp -m logpulse status
& $lp -m logpulse.data.validate --dataset all --source sample
```

Generate artifacts for BGL. Set `$dataset = "openstack"` and repeat to analyze OpenStack.

```powershell
$dataset = "bgl"
& $lp -m logpulse.data.profile --dataset $dataset --source sample
& $lp -m logpulse.agents.oracle.patterns --dataset $dataset --source sample
& $lp -m logpulse.agents.oracle.forecast --dataset $dataset --source sample
& $lp -m logpulse analyze --dataset $dataset --source sample --no-llm
& $lp -m logpulse replay --dataset $dataset --source sample
& $lp -m logpulse scorecard --dataset $dataset --source sample
& $lp -m logpulse report --dataset $dataset --source sample
& $lp -m logpulse api
```

Start Vite in a separate terminal, then choose **Live**, the dataset you analyzed, and **sample**. For Docker, prepare the same data and outputs on the host and start Compose. The CLI also provides `python -m logpulse dashboard` to launch Vite and the API together after the frontend dependencies are installed. The legacy Streamlit dashboard can be started separately with `python -m streamlit run dashboard/app.py`.

`analyze` defaults to the last 24 hours of the test period. Use `--hours 0` for the entire test period or supply explicit UTC `--start` and `--end` timestamps. To evaluate predictions across the test period, generate the backtest before rebuilding the scorecard and report:

```powershell
& $lp -m logpulse.agents.oracle.prediction --dataset bgl --source sample --backtest
& $lp -m logpulse scorecard --dataset bgl --source sample
& $lp -m logpulse report --dataset bgl --source sample
```

### Build data from raw logs

The bundled archive contains processed Parquet tables. The downloader retrieves the raw Loghub datasets for rebuilding or using the `full` source. Run from the root after installing Python dependencies:

```powershell
& $lp scripts/p1_download_data.py
& $lp -m logpulse build --dataset all --source full
& $lp -m logpulse.data.validate --dataset all --source full
& $lp -m logpulse.data.baselines --source full
```

Use the same artifact-generation commands with `--source full` after building. To regenerate the processed sample from the downloaded raw logs, run `python -m logpulse build --dataset all --source sample`. The sample is a contiguous BGL week and the OpenStack abnormal log. BGL uses five-minute metric and replay steps and a 60-minute prediction horizon. OpenStack uses one-minute steps and a 10-minute horizon. OpenStack has only four labeled failed VMs, with all four in the training period of the full build. Live forecast and evaluation coverage can therefore be sparse. See the [data preparation guide](logpulse/data/README.md) for dataset sizes, parsing assumptions, splits, and baseline methodology.

## How the analysis works

1. The data layer parses and normalizes logs, extracts Drain3 templates, aggregates component metrics, builds ground-truth incident labels, and records a chronological train/test split.
2. **Sentinel** uses training-period baselines and detectors to flag rate changes, new templates, sequence changes, corrected-error trends, and latency anomalies. It packages supporting lines and mines early-warning patterns.
3. **Skeptic** checks candidate anomalies against available evidence and returns confirmed, dismissed, or needs-more-evidence verdicts. The monitoring graph allows one evidence retry.
4. **Oracle** links anomalies across time, components, and OpenStack request or instance IDs. It ranks root causes, builds evidence graphs, matches precursor sequences called Failure DNA, and estimates component risk and time to failure where possible. The forecast uses LightGBM with conformal calibration when the training data supports it, and quantile fallback for sparse training data.
5. **Advisor** matches incidents and predictions to operator playbooks, sanitizes recommendations, and renders the report. A separate LangGraph workflow plans a question, gathers evidence from relevant agents, and produces an answer with validated citations.

Ground-truth labels support training and evaluation. Detection and live prediction use observations available at the analysis time. Replay advances through historical observations around a selected incident. The scorecard tracks precision, recall, lead time, warned share, false-alarm reduction, and interval coverage when available. The optional chaos experiment injects synthetic precursors into an in-memory evaluation window and writes a separate result.

## CLI reference

Run `python -m logpulse --help` and `python -m logpulse <command> --help` for options. Installing the project with `python -m pip install -e .` also exposes the `logpulse` command.

| Commands | Use |
| --- | --- |
| `status`, `build`, `profile`, `baselines` | Inspect setup, build processed data, or view dataset profiles and baseline results. |
| `analyze`, `anomalies`, `show`, `warnings` | Run analysis or inspect saved anomalies, verdicts, evidence, and early warnings. |
| `trace`, `timeline`, `incidents`, `predict` | Trace OpenStack IDs, inspect a time window, view root causes, or see forecast and component health. |
| `recommend`, `ask`, `report` | Review recommendations, ask an evidence-backed question, or write the Markdown report. |
| `replay`, `scorecard` | Re-run the agents around the selected ground-truth incident and evaluate results. |
| `api`, `dashboard` | Start the API or React development dashboard. |

```powershell
& $lp -m logpulse ask "Why is R03 at risk and what should I do?" --dataset bgl --source sample --no-llm
& $lp -m logpulse incidents --dataset openstack --source sample
& $lp -m logpulse.data.chaos --dataset bgl --source sample -n 5 --seed 7
```

Other demo questions include “Which alerts were false alarms?”, “What will fail next?”, and “What caused the nova-compute incident?”

## API reference

Use `bgl` or `openstack` for `{dataset}` and `sample` or `full` for `source`. Pass `source` explicitly for reproducible requests. The profile route defaults to `full` and the other dataset routes default to `sample`.

| Method and path | Inputs and result |
| --- | --- |
| GET `/api/health` | Service status. |
| GET `/api/events` | Comma-separated `ids` with dataset prefixes and optional `source`. Returns redacted evidence references. |
| GET `/api/{dataset}/summary` | Counts from saved artifacts, including at-risk and critical components. |
| GET `/api/{dataset}/{artifact}` | Lists return `[]` when missing. Supported lists are `anomalies`, `early_warnings`, `trials`, `incidents`, `predictions`, `recommendations`, `route_log`, `health`, `failure_patterns`, `evidence_graphs`, `replay`, and `backtest_predictions`. `profile`, `demo_scenario`, and `scorecard` return objects or HTTP 404 when missing. Anomalies accept a `component` filter and trials accept a `verdict` filter. |
| GET `/api/{dataset}/report` | Markdown from the saved report or generated from current artifacts if the file is absent. `download=true` adds the attachment header. |
| POST `/api/{dataset}/run` | JSON with `source` and optional timezone-aware ISO `start` and `end`. Runs monitoring, saves artifacts, and returns counts. |
| POST `/api/{dataset}/ask` | JSON with `source` and `question`. Returns an Advisor answer with citations and relevant recommendations. |
| POST `/api/{dataset}/replay` | JSON with `source` and optional `incident_id`. Returns replay frames. |

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/api/bgl/summary?source=sample"
Invoke-RestMethod "http://127.0.0.1:8000/api/bgl/ask" -Method Post -ContentType "application/json" -Body (@{source="sample"; question="What will fail next?"} | ConvertTo-Json)
```

## Configuration and artifacts

Set variables in the shell before starting the relevant processes. For Gemini locally, copy [the example environment file](.env.example) to `.env` and fill in the model and keys you use. Docker Compose loads the optional file and sets the data and output paths to the mounted directories.

| Setting | Purpose |
| --- | --- |
| `LOGPULSE_SOURCE` | Default source for commands that use the shared configuration. Defaults to `sample`. |
| `LOGPULSE_DATA_DIR`, `LOGPULSE_OUTPUT_DIR` | Data and output roots. Default to `data/` and `outputs/` at the repository root. |
| `LOGPULSE_API_URL` | API target for the Vite development proxy. Defaults to `http://127.0.0.1:8000`. |
| `LOGPULSE_LLM_MODE` | `off` uses deterministic logic. `live` uses Gemini when a key is available. `recorded` replays cached responses for matching prompts and model, with deterministic fallback on a cache miss. |
| `GEMINI_MODEL`, `GEMINI_API_KEY` | Model and shared key. Optional `GEMINI_API_KEY_SENTINEL`, `GEMINI_API_KEY_SKEPTIC`, `GEMINI_API_KEY_ORACLE`, and `GEMINI_API_KEY_ADVISOR` override the shared key for their agents. |

The LLM client redacts prompts and caches successful live responses under `outputs/llm_cache/`. To rehearse offline, ask the demo questions in `live` mode, then switch to `recorded` with the same model, output directory, questions, and analysis context. Keep `.env` and generated caches local.

| Location | Contents |
| --- | --- |
| `data/raw/{dataset}/` | Downloaded source logs and dataset metadata. |
| `data/processed/{source}/{dataset}/` | `events.parquet`, `templates.parquet`, `metrics.parquet`, `incidents.parquet`, and `split.json`. |
| `outputs/{source}/{dataset}/` | The API artifacts listed above, `ttf_model.pkl` from forecast training, optional `chaos.json`, and `report.md`. |
| `outputs/baselines.json` | Existing-method comparison generated by the baselines module. |
| `web/public/demo/sample/{dataset}/` | Bundled dashboard fixtures, including `answers.json` for Demo Q&A. |

If Live lists are empty or an object returns 404, check the dataset and source, validate that the processed tables exist, and run the command that generates the artifact. Rebuild the saved report after updating the underlying artifacts. If Vite cannot reach Live mode, check the API health endpoint and the proxy target.

## Repository map and verification

| Path | Role |
| --- | --- |
| `logpulse/data/` | Parsers, template extraction, processed store, profiles, baselines, validation, replay, evaluation, and chaos experiment. |
| `logpulse/agents/` | Sentinel, Skeptic, Oracle, and Advisor. |
| `logpulse/graph/`, `logpulse/llm/` | Monitoring and Q&A graphs, Gemini client, redaction, and recorded responses. |
| `logpulse/api/`, `logpulse/cli.py`, `logpulse/__main__.py` | FastAPI service and CLI entry points. |
| `logpulse/contracts.py`, `logpulse/config.py`, `logpulse/io.py` | Shared Pydantic models, defaults, and artifact I/O. |
| `web/`, `dashboard/` | React, TypeScript, and Vite frontend plus the legacy Streamlit dashboard. |
| `scripts/`, `notebooks/` | Data download, preparation, demo fixture generation, dataset summaries, and exploratory notebooks for data, Failure DNA, and OpenStack traces. |
| `tests/` | Data, agent, graph, LLM, contract, API, legacy-dashboard, and React fixture coverage. |
| `docs/`, `person*_plan_day*.md` | Diagrams and the original per-person implementation and handoff plans. |

From the repository root, with dependencies installed:

```powershell
$env:LOGPULSE_LLM_MODE = "off"
& $lp -m pytest
npm.cmd --prefix web run typecheck
npm.cmd --prefix web run build
docker compose config
```

The production web build goes to `web/dist/`. FastAPI serves it when that directory contains a built app. For additional project context, see [Architecture](architecture.md) and the [implementation plan](implementation.md).
