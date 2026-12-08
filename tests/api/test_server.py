import sys
from types import ModuleType

import pytest
from fastapi.testclient import TestClient

from logpulse.agents.advisor import tools
from logpulse.api import server
from logpulse.contracts import Prediction
from logpulse.io import save_json, save_models


@pytest.fixture
def api(tmp_path, monkeypatch):
    def path(dataset, source, filename):
        return tmp_path / source / dataset / filename

    monkeypatch.setattr(server, "output_path", path)
    monkeypatch.setattr(tools, "output_path", path)
    with TestClient(server.app) as client:
        yield client, path


def test_empty_artifacts_and_summary(api):
    client, _ = api
    for artifact in server.ARTIFACTS:
        response = client.get(f"/api/bgl/{artifact}")
        assert response.status_code == 200
        assert response.json() == []
    for artifact in server.SINGLE_ARTIFACTS:
        assert client.get(f"/api/bgl/{artifact}").status_code == 404
    assert set(client.get("/api/bgl/summary").json().values()) == {0}
    assert client.get("/api/bgl/unknown").status_code == 404


def test_saved_prediction_and_health_summary(api):
    client, path = api
    prediction = Prediction(
        prediction_id="p1", dataset="bgl", component="R02", as_of="2005-11-21T00:00:00Z",
        risk_score=0.8, risk_level="HIGH", explanation="Test evidence",
    )
    save_models(path("bgl", "full", "predictions.json"), [prediction])
    save_json(path("bgl", "full", "health.json"), [{
        "dataset": "bgl", "component": "R02", "as_of": "2005-11-21T00:00:00Z",
        "status": "at_risk", "risk_score": 0.8, "risk_level": "HIGH", "summary": "Risk elevated",
    }])
    assert client.get("/api/bgl/predictions?source=full").json() == [prediction.model_dump(mode="json")]
    summary = client.get("/api/bgl/summary?source=full").json()
    assert (summary["predictions"], summary["health_at_risk"]) == (1, 1)


def test_report_download_and_cors(api):
    client, path = api
    generated = client.get("/api/openstack/report")
    assert generated.status_code == 200
    assert generated.text.startswith("# LogPulse report")
    report = path("openstack", "sample", "report.md")
    report.parent.mkdir(parents=True)
    report.write_text("# LogPulse", encoding="utf-8")
    response = client.get("/api/openstack/report?download=true", headers={"Origin": "http://localhost:8501"})
    assert response.text == "# LogPulse"
    assert response.headers["content-type"].startswith("text/markdown")
    assert response.headers["content-disposition"] == "attachment; filename=logpulse_openstack_sample_report.md"
    assert response.headers["access-control-allow-origin"] == "*"


def test_events_and_replay_delegate(api, monkeypatch):
    client, _ = api
    def get_events(event_ids, source):
        assert (event_ids, source) == (["bgl:1", "bgl:2"], "sample")
        return []

    monkeypatch.setattr(tools, "get_events", get_events)
    assert client.get("/api/events?ids=bgl:1,bgl:2,bgl:1").json() == []
    assert client.get("/api/events?ids=invalid").status_code == 422
    monkeypatch.setitem(sys.modules, "logpulse.data.replay", None)
    assert client.post("/api/bgl/replay", json={}).status_code == 501

    module = ModuleType("logpulse.data.replay")
    def run_replay(dataset, source, incident_id):
        assert (dataset, source, incident_id) == ("bgl", "full", "i1")
        return []

    module.run_replay = run_replay
    monkeypatch.setitem(sys.modules, module.__name__, module)
    response = client.post("/api/bgl/replay", json={"source": "full", "incident_id": "i1"})
    assert response.status_code == 200
    assert response.json() == []
