# LogPulse

LogPulse analyzes BGL and OpenStack logs and presents incidents, predictions, and evidence in a dashboard.

## Run with Docker

Use Docker Compose 2.24 or later. From the repository root, run:

```sh
docker compose up --build
```

Open the [dashboard](http://127.0.0.1:8501) or [API docs](http://127.0.0.1:8000/docs). The services mount the local `data/` and `outputs/` directories. If you have the bundled sample archive, extract its `sample/` folder under `data/processed/` before running analysis. See the [data preparation guide](logpulse/data/README.md) for a fresh build.

Gemini is off by default. To enable it for the local API, copy `.env.example` to `.env`, set `LOGPULSE_LLM_MODE=live`, and configure your Gemini key locally. The dashboard talks to the API over Compose's internal network.
