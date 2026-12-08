import pytest

from logpulse.agents.advisor import router
from logpulse.contracts import AgentName


@pytest.mark.parametrize(
    ("pending", "confirmed", "retries", "expected_route", "expected_retries"),
    [
        (["candidate"], ["confirmed"], 0, "sentinel", 1),
        (["candidate"], ["confirmed"], 1, "oracle", 1),
        ([], ["confirmed"], 0, "oracle", 0),
        (["candidate"], [], 1, "end", 1),
        ([], [], 0, "end", 0),
    ],
)
def test_monitoring_route(pending, confirmed, retries, expected_route, expected_retries):
    update = router.decide_after_skeptic({
        "needs_evidence": pending, "confirmed": confirmed, "retry_count": retries,
        "lookback_minutes": 60,
    })
    assert router.route_after_skeptic(update) == expected_route
    assert update["retry_count"] == expected_retries
    assert update["route_log"][0].reason


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Why did it fail?", [AgentName.ORACLE]),
        ("Show the spikes and anomalies", [AgentName.SENTINEL]),
        ("Is this normal noise?", [AgentName.SKEPTIC]),
        ("Are these errors normal?", [AgentName.SENTINEL, AgentName.SKEPTIC]),
        ("Show an overview", [AgentName.ORACLE, AgentName.SENTINEL, AgentName.SKEPTIC]),
    ],
)
def test_question_keyword_routing_with_llm_off(monkeypatch, question, expected):
    monkeypatch.setenv("LOGPULSE_LLM_MODE", "off")
    assert router.route_question(question).agents == expected


def test_question_routing_accepts_valid_model_selection(monkeypatch):
    result = router.QuestionRoute(agents=[AgentName.SKEPTIC], reason="Check alert validity")
    monkeypatch.setattr(router, "complete_json", lambda *args, **kwargs: result)
    assert router.route_question("Is this worth paging on?") == result


@pytest.mark.parametrize("agents", [[AgentName.ADVISOR], [AgentName.ORACLE, AgentName.ORACLE]])
def test_question_routing_rejects_invalid_model_selection(monkeypatch, agents):
    result = router.QuestionRoute(agents=agents, reason="Test routing")
    monkeypatch.setattr(router, "complete_json", lambda *args, **kwargs: result)
    assert router.route_question("Show error spikes").agents == [AgentName.SENTINEL]
