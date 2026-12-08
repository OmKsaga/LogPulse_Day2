from pathlib import Path

from streamlit.testing.v1 import AppTest

from logpulse import config
from logpulse.io import save_json

APP = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"


def test_dashboard_renders_artifacts_and_missing_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(config, "DEFAULT_SOURCE", "sample")
    output = tmp_path / "sample" / "bgl"
    at = "2017-05-16T00:00:00Z"
    evidence = {
        "event_id": "bgl:1", "timestamp": at, "component": "R02",
        "template_id": "t1", "level": "WARNING", "snippet": "Peer 192.0.2.1 timed out",
    }
    save_json(output / "profile.json", {
        "n_events": 14, "days": 1, "incidents": {"total": 1}, "levels": {"WARNING": 2},
        "components": [{"component": "R02", "events": 14}],
        "top_templates": [{"template_id": "t1", "count": 2}],
        "events_per_day": [{"date": "2017-05-16", "events": 14, "alerts": 2}],
    })
    save_json(output / "anomalies.json", [{
        "anomaly_id": "a1", "dataset": "bgl", "component": "R02", "detector": "rate_spike",
        "window_start": at, "window_end": "2017-05-16T00:05:00Z", "metric_name": "event_count",
        "observed": 10, "expected": 2, "score": 5, "severity": "HIGH", "summary": "Volume rose",
        "evidence": [evidence],
    }])
    save_json(output / "trials.json", [{
        "anomaly_id": "a1", "verdict": "CONFIRMED", "confidence": 0.8, "real_score": 0.8,
        "checks": [], "prosecution": ["Repeated"], "defense": [], "rationale": "Persistent",
        "evidence": [evidence],
    }])
    save_json(output / "early_warnings.json", [{
        "signal_id": "s1", "dataset": "bgl", "detector": "rate_spike", "support": 2,
        "precision": 0.6, "median_lead_minutes": 10, "description": "Event count rises",
        "examples": [evidence],
    }])
    save_json(output / "route_log.json", [{
        "at_node": "advisor_route", "next_node": "oracle", "reason": "Confirmed",
    }])

    app = AppTest.from_file(str(APP), default_timeout=20).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Overview", "Anomalies", "On Trial", "Early Warnings", "Agent Flow",
    ]
    assert [metric.value for metric in app.metric] == ["14", "1", "1"]
    assert [snippet.value for snippet in app.code] == ["Peer <IP> timed out"] * 3
    assert any("advisor_route → Oracle" in item.value for item in app.text)
    app.selectbox(key="dataset").select("openstack").run()
    assert not app.exception
    assert len(app.info) == 5
