"""Bind implemented agents, using stubs only when their modules are absent."""
from functools import wraps
from importlib import import_module

from logpulse.agents.advisor.router import decide_after_skeptic as advisor_route
from logpulse.agents.advisor.router import route_after_skeptic
from logpulse.graph import stubs
from logpulse.llm.client import llm_agent


def _agent(module: str, name: str, fallback):
    try:
        implementation = import_module(f"logpulse.agents.{module}")
    except ModuleNotFoundError as exc:
        if exc.name != f"logpulse.agents.{module}":
            raise
        return fallback
    return getattr(implementation, name)


def _as_agent(agent: str, node):
    """Run ``node`` with LLM calls attributed to ``agent`` (per-agent Gemini key, see llm.client)."""
    @wraps(node)
    def wrapped(state):
        with llm_agent(agent):
            return node(state)
    wrapped.implementation = node
    return wrapped


_sentinel_impl = _agent("sentinel.agent", "run_sentinel", stubs.stub_run_sentinel)
_skeptic_impl = _agent("skeptic.agent", "run_skeptic", stubs.stub_run_skeptic)
_oracle_impl = _agent("oracle.agent", "run_oracle", stubs.stub_run_oracle)
_advisor_impl = _agent("advisor.agent", "advisor_recommend", stubs.stub_advisor_recommend)

# run.py compares these with the stubs, so stubs stay unwrapped (no LLM calls in them anyway)
run_sentinel = _sentinel_impl if _sentinel_impl is stubs.stub_run_sentinel else _as_agent("sentinel", _sentinel_impl)
run_skeptic = _skeptic_impl if _skeptic_impl is stubs.stub_run_skeptic else _as_agent("skeptic", _skeptic_impl)
run_oracle = _oracle_impl if _oracle_impl is stubs.stub_run_oracle else _as_agent("oracle", _oracle_impl)
advisor_recommend = (
    _advisor_impl if _advisor_impl is stubs.stub_advisor_recommend else _as_agent("advisor", _advisor_impl)
)
