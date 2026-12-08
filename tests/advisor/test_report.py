from datetime import datetime, timezone

from logpulse.agents.advisor import report, tools
from logpulse.contracts import Anomaly, EvidenceRef, Prediction, Recommendation, RouteDecision, TrialResult
from logpulse.io import save_models

NOW = datetime(2005, 11, 27, tzinfo=timezone.utc)


def test_report_from_partial_artifacts(tmp_path, monkeypatch):
    def path(dataset, source, filename):
        return tmp_path / dataset / source / filename

    monkeypatch.setattr(report, "output_path", path)
    monkeypatch.setattr(tools, "output_path", path)
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "off")
    evidence = EvidenceRef(
        event_id="bgl:17", timestamp=NOW, component="R06", template_id="bgl_T1",
        level="WARNING", snippet="Parity fault from 192.0.2.1 <script>",
    )
    prediction = Prediction(
        prediction_id="p1", dataset="bgl", component="R06", as_of=NOW, risk_score=0.8,
        risk_level="HIGH", explanation="DDR warnings", evidence=[evidence],
        ttf_lower_minutes=8, ttf_upper_minutes=19,
    )
    recommendation = Recommendation(
        recommendation_id="r1", target_id="p1", title="Inspect memory", steps=["Review card diagnostics"],
        rationale="DDR warnings", expected_impact="Confirm fault", confidence=0.8, risk="HIGH",
        evidence=[evidence],
    )
    anomaly = Anomaly(
        anomaly_id="a1", dataset="bgl", component="R06", detector="rate_spike", window_start=NOW,
        window_end=NOW, metric_name="event_count", observed=10, expected=2, score=4,
        severity="HIGH", summary="Volume rose", evidence=[evidence],
    )
    trial = TrialResult(
        anomaly_id="a1", verdict="DISMISSED", confidence=0.8, real_score=0.2,
        checks=[], prosecution=[], defense=[], rationale="Brief spike", evidence=[evidence],
    )
    route = RouteDecision(at_node="advisor_route", next_node="oracle", reason="Test routing")
    for filename, model in (
        ("predictions.json", prediction), ("recommendations.json", recommendation),
        ("anomalies.json", anomaly), ("trials.json", trial), ("route_log.json", route),
    ):
        save_models(path("bgl", "sample", filename), [model])
    markdown = report.write_report("bgl", "sample").read_text(encoding="utf-8")
    assert "8–19 min" in markdown and "Skeptic dismissed 1 alerts." in markdown
    assert "Review card diagnostics" in markdown and "Human approval required: Yes" in markdown
    assert "## Scorecard" not in markdown
    assert "192.0.2.1" not in markdown and "<script>" not in markdown
    assert markdown.split("## Evidence appendix")[1].count("[bgl:17]") == 1
    assert "Volume rose" not in report.build_report("bgl", "sample", top=0)
