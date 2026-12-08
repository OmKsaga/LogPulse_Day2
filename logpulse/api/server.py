"""HTTP endpoints for LogPulse monitoring and saved results."""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import AwareDatetime, BaseModel, Field, field_validator, model_validator

from logpulse.agents.advisor import tools
from logpulse.agents.advisor.qa import answer_question
from logpulse.agents.advisor.report import build_report
from logpulse.config import ROOT_DIR, output_path
from logpulse.contracts import (
    AdvisorAnswer, Anomaly, ComponentHealth, CorrelatedIncident, DemoScenario, EarlyWarning,
    EvidenceGraph, EvidenceRef, FailurePattern, Prediction, Recommendation, ReplayFrame,
    RouteDecision, Scorecard, TrialResult, Verdict,
)
from logpulse.graph.run import run_monitoring
from logpulse.io import load_json, load_models

Dataset = Literal["bgl", "openstack"]
Source = Literal["sample", "full"]

app = FastAPI(title="LogPulse")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])

ARTIFACTS: dict[str, tuple[str, type[BaseModel]]] = {
    key: (f"{key}.json", model) for key, model in {
        "anomalies": Anomaly, "early_warnings": EarlyWarning, "trials": TrialResult,
        "incidents": CorrelatedIncident, "predictions": Prediction, "recommendations": Recommendation,
        "route_log": RouteDecision, "health": ComponentHealth, "failure_patterns": FailurePattern,
        "evidence_graphs": EvidenceGraph, "replay": ReplayFrame, "backtest_predictions": Prediction,
    }.items()
}
SINGLE_ARTIFACTS: dict[str, tuple[str, type[BaseModel] | None]] = {
    "scorecard": ("scorecard.json", Scorecard),
    "demo_scenario": ("demo_scenario.json", DemoScenario),
    "profile": ("profile.json", None),
}


class RunRequest(BaseModel):
    source: Source = "sample"
    start: AwareDatetime | None = None
    end: AwareDatetime | None = None

    @model_validator(mode="after")
    def check_window(self) -> RunRequest:
        if self.start is not None and self.end is not None and self.start >= self.end:
            raise ValueError("start must precede end")
        return self


class RunSummary(BaseModel):
    anomalies: int
    trials: int
    confirmed: int
    needs_evidence: int
    incidents: int
    predictions: int
    recommendations: int
    route_decisions: int
    health_at_risk: int = 0


class ReplayRequest(BaseModel):
    source: Source = "sample"
    incident_id: str | None = None


class AskRequest(BaseModel):
    source: Source = "sample"
    question: str = Field(min_length=1)

    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, value):
        return value.strip() if isinstance(value, str) else value


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/events")
def events(ids: str, source: Source = "sample") -> list[EvidenceRef]:
    event_ids = list(dict.fromkeys(value.strip() for value in ids.split(",") if value.strip()))
    if any(event_id.partition(":")[0] not in ("bgl", "openstack") or ":" not in event_id
           for event_id in event_ids):
        raise HTTPException(422, "Expected BGL or OpenStack event IDs.")
    try:
        return tools.get_events(event_ids, source)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Processed evidence data is missing.") from exc


@app.get("/api/{dataset}/profile")
def profile(dataset: Dataset, source: Source = "full") -> dict:
    try:
        data = load_json(output_path(dataset, source, "profile.json"))
    except FileNotFoundError as exc:
        raise HTTPException(404, "Dataset profile has not been generated.") from exc
    if not isinstance(data, dict):
        raise HTTPException(500, "Dataset profile must be a JSON object.")
    return data


@app.get("/api/{dataset}/anomalies")
def anomalies(dataset: Dataset, source: Source = "sample", component: str | None = None) -> list[Anomaly]:
    return tools.get_anomalies(dataset, source, component)


@app.get("/api/{dataset}/early_warnings")
def early_warnings(dataset: Dataset, source: Source = "sample") -> list[EarlyWarning]:
    return tools.get_early_warnings(dataset, source)


@app.get("/api/{dataset}/trials")
def trials(dataset: Dataset, source: Source = "sample", verdict: Verdict | None = None) -> list[TrialResult]:
    return tools.get_trials(dataset, source, verdict)


@app.get("/api/{dataset}/incidents")
def incidents(dataset: Dataset, source: Source = "sample") -> list[CorrelatedIncident]:
    return tools.get_incidents(dataset, source)


@app.get("/api/{dataset}/predictions")
def predictions(dataset: Dataset, source: Source = "sample") -> list[Prediction]:
    return tools.get_predictions(dataset, source)


@app.get("/api/{dataset}/recommendations")
def recommendations(dataset: Dataset, source: Source = "sample") -> list[Recommendation]:
    return load_models(output_path(dataset, source, "recommendations.json"), Recommendation)


@app.get("/api/{dataset}/route_log")
def route_log(dataset: Dataset, source: Source = "sample") -> list[RouteDecision]:
    return load_models(output_path(dataset, source, "route_log.json"), RouteDecision)


def _at_risk(dataset: Dataset, source: Source) -> int:
    health_rows = load_models(output_path(dataset, source, "health.json"), ComponentHealth)
    return sum(row.status in ("at_risk", "critical") for row in health_rows)


@app.get("/api/{dataset}/summary")
def summary(dataset: Dataset, source: Source = "sample") -> RunSummary:
    trial_rows = tools.get_trials(dataset, source)
    return RunSummary(
        anomalies=len(tools.get_anomalies(dataset, source)),
        trials=len(trial_rows),
        confirmed=sum(trial.verdict == Verdict.CONFIRMED for trial in trial_rows),
        needs_evidence=sum(trial.verdict == Verdict.NEEDS_MORE_EVIDENCE for trial in trial_rows),
        incidents=len(tools.get_incidents(dataset, source)),
        predictions=len(tools.get_predictions(dataset, source)),
        recommendations=len(recommendations(dataset, source)),
        route_decisions=len(route_log(dataset, source)),
        health_at_risk=_at_risk(dataset, source),
    )


@app.get("/api/{dataset}/report", response_class=PlainTextResponse)
def report(dataset: Dataset, source: Source = "sample", download: bool = False) -> PlainTextResponse:
    path = output_path(dataset, source, "report.md")
    try:
        markdown = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        markdown = build_report(dataset, source)
    headers = {}
    if download:
        headers["Content-Disposition"] = f"attachment; filename=logpulse_{dataset}_{source}_report.md"
    return PlainTextResponse(markdown, media_type="text/markdown", headers=headers)


@app.get("/api/{dataset}/{artifact}")
def get_artifact(dataset: Dataset, artifact: str, source: Source = "sample"):
    if artifact in ARTIFACTS:
        filename, model = ARTIFACTS[artifact]
        return load_models(output_path(dataset, source, filename), model)
    if artifact in SINGLE_ARTIFACTS:
        filename, single_model = SINGLE_ARTIFACTS[artifact]
        try:
            data = load_json(output_path(dataset, source, filename))
        except FileNotFoundError as exc:
            raise HTTPException(404, f"{artifact} has not been generated.") from exc
        if not isinstance(data, dict):
            raise HTTPException(500, f"{artifact} must be a JSON object.")
        return single_model.model_validate(data) if single_model is not None else data
    raise HTTPException(404, "Unknown artifact.")


@app.post("/api/{dataset}/run")
def monitor(dataset: Dataset, request: RunRequest) -> RunSummary:
    try:
        state = run_monitoring(dataset, request.source, request.start, request.end)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Required monitoring data has not been generated.") from exc
    # Graph state is initialized with all result collections, even on an empty run.
    return RunSummary(
        anomalies=len(state["anomalies"]),
        trials=len(state["trials"]),
        confirmed=len(state["confirmed"]),
        needs_evidence=len(state["needs_evidence"]),
        incidents=len(state["incidents"]),
        predictions=len(state["predictions"]),
        recommendations=len(state["recommendations"]),
        route_decisions=len(state["route_log"]),
        health_at_risk=_at_risk(dataset, request.source),
    )


@app.post("/api/{dataset}/ask")
def ask(dataset: Dataset, request: AskRequest) -> AdvisorAnswer:
    return answer_question(request.question, dataset, request.source)


@app.post("/api/{dataset}/replay")
def replay(dataset: Dataset, request: ReplayRequest) -> list[ReplayFrame]:
    try:
        from logpulse.data.replay import run_replay
    except ModuleNotFoundError as exc:
        if exc.name != "logpulse.data.replay":
            raise
        raise HTTPException(501, "Replay is waiting for the data branch to be integrated.") from exc
    try:
        return run_replay(dataset, request.source, request.incident_id)
    except (FileNotFoundError, KeyError) as exc:
        raise HTTPException(404, "Replay data or incident was not found.") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


web_dist = ROOT_DIR / "web" / "dist"
if (web_dist / "index.html").is_file():
    def dashboard_page() -> FileResponse:
        return FileResponse(web_dist / "index.html")

    # BrowserRouter needs the app shell when a page is opened directly or refreshed.
    for page in ("workflow", "anomalies", "incidents", "predictions", "recommendations", "replay", "ask", "report"):
        app.add_api_route(f"/{page}", dashboard_page, methods=["GET"], include_in_schema=False)
    app.mount("/", StaticFiles(directory=web_dist, html=True), name="dashboard")
