import pytest
from fastapi.testclient import TestClient

from logpulse.agents.advisor import tools
from logpulse.api import server
from logpulse.graph import run, stubs
from logpulse.io import save_json


@pytest.fixture
def api(tmp_path, monkeypatch):
    def path(dataset, source, filename):
        return tmp_path / source / dataset / filename

    for module in (server, tools, run, stubs):
        monkeypatch.setattr(module, "output_path", path)
    monkeypatch.setattr(run, "processed_path", path)
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "off")
    with TestClient(server.app) as client:
        yield client, path


def test_read_endpoints(api):
    client, path = api
    assert client.get("/api/health").json() == {"status": "ok"}
    assert client.get("/api/bgl/profile").status_code == 404
    save_json(path("bgl", "full", "profile.json"), {"n_events": 10})
    assert client.get("/api/bgl/profile").json() == {"n_events": 10}
    for output in ("anomalies", "trials", "early_warnings", "incidents", "predictions",
                   "recommendations", "route_log"):
        response = client.get(f"/api/bgl/{output}")
        assert response.status_code == 200
        assert response.json() == []

    save_json(path("openstack", "full", "anomalies.json"), [{
        "anomaly_id": "a1", "dataset": "openstack", "component": "nova-api",
        "detector": "rate_spike", "window_start": "2017-05-16T00:00:00Z",
        "window_end": "2017-05-16T01:00:00Z", "metric_name": "event_count",
        "observed": 10, "expected": 2, "score": 5, "severity": "HIGH", "summary": "Volume rose",
    }])
    response = client.get("/api/openstack/anomalies?source=full&component=nova-api")
    assert response.status_code == 200
    assert [item["anomaly_id"] for item in response.json()] == ["a1"]
    assert client.get("/api/openstack/anomalies?source=full&component=nova-compute").json() == []
    assert client.get("/api/bgl/trials?verdict=invalid").status_code == 422
    assert client.get("/api/invalid/profile").status_code == 422
    assert client.get("/api/bgl/anomalies?source=invalid").status_code == 422


def test_monitor_runs_graph_and_serves_route_log(api):
    client, _ = api
    assert client.post("/api/bgl/run", json={"source": "sample"}).status_code == 404
    body = {"source": "sample", "start": "2017-05-16T00:00:00Z", "end": "2017-05-16T01:00:00Z"}
    response = client.post("/api/openstack/run", json=body)
    assert response.status_code == 200
    assert response.json()["anomalies"] == 0
    assert response.json()["route_decisions"] == 1
    assert client.get("/api/openstack/route_log").json()[0]["next_node"] == "end"
    assert client.post("/api/openstack/run", json={**body, "start": body["end"]}).status_code == 422


def test_ask_returns_router_selection_offline(api):
    client, _ = api
    response = client.post("/api/bgl/ask", json={"source": "full", "question": "Are the spikes normal?"})
    assert response.status_code == 200
    assert response.json()["agents_consulted"] == ["sentinel", "skeptic"]
    assert response.json()["cited_event_ids"] == []
    assert client.post("/api/bgl/ask", json={"question": "  "}).status_code == 422
