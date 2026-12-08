# LogPulse

LogPulse analyzes BGL and OpenStack logs and presents incidents, predictions, and evidence in a dashboard.

## Run the React dashboard locally

Use Node.js 22 and run these commands from the repository root:

```powershell
npm.cmd --prefix web ci
npm.cmd --prefix web run dev
```

Open [localhost:5173](http://localhost:5173) and choose **Demo** with the **sample** source to explore the bundled fixtures. Day 2 Demo forecasts and replay are illustrative.

## Run the live pipeline locally

Use Python 3.11 or 3.12. In a second PowerShell terminal at the repository root, install the dependencies and extract the bundled sample if you do not already have processed data:

```powershell
python -m venv .venv
$lp = ".\.venv\Scripts\python.exe"
& $lp -m pip install -r requirements.txt
if (!(Test-Path data/processed/sample)) {
    New-Item -ItemType Directory -Force data/processed | Out-Null
    tar -xf logpulse_sample_H1.zip -C data/processed
}
$env:LOGPULSE_LLM_MODE = "off"
& $lp -m logpulse.data.profile --dataset bgl --source sample
& $lp -m logpulse.agents.oracle.patterns --dataset bgl --source sample
& $lp -m logpulse.agents.oracle.forecast --dataset bgl --source sample
& $lp -m logpulse analyze --dataset bgl --source sample --no-llm
& $lp -m logpulse.data.replay --dataset bgl --source sample
& $lp -m logpulse scorecard --dataset bgl --source sample
& $lp -m logpulse report --dataset bgl --source sample
& $lp -m uvicorn logpulse.api.server:app --port 8000
```

Select **Live**, **BGL**, and **sample** in the dashboard. Live artifacts are generated from the available data and model, so the replay and scorecard depend on the actual forecasts. For a scorecard across the entire test period, run `python -m logpulse.agents.oracle.prediction --dataset bgl --source sample --backtest` in your virtual environment before rebuilding the scorecard. See the [data preparation guide](logpulse/data/README.md) for full datasets.

## Run with Docker

With Docker Compose 2.24 or later, run `docker compose up --build` from the repository root. The image builds the React dashboard and serves it on the same port as FastAPI. Open the [dashboard](http://127.0.0.1:8000) or [API docs](http://127.0.0.1:8000/docs). Compose mounts local `data/` and `outputs/`, so it can use the data and artifacts prepared above. Demo mode works with the bundled fixtures.

Gemini is off by default in Docker. To enable it, copy `.env.example` to `.env`, set `LOGPULSE_LLM_MODE=live`, and configure your Gemini key locally.
