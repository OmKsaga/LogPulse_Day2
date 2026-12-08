"""Compile the LogPulse workflows using RecoverIT's StateGraph builder pattern."""
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from logpulse.agents.advisor import qa
from logpulse.graph import nodes
from logpulse.graph.state import PipelineState


def build_monitoring_graph() -> CompiledStateGraph:
    graph = StateGraph(PipelineState)
    graph.add_node("sentinel", nodes.run_sentinel)
    graph.add_node("skeptic", nodes.run_skeptic)
    graph.add_node("advisor_route", nodes.advisor_route)
    graph.add_node("oracle", nodes.run_oracle)
    graph.add_node("advisor_recommend", nodes.advisor_recommend)
    graph.add_edge(START, "sentinel")
    graph.add_edge("sentinel", "skeptic")
    graph.add_edge("skeptic", "advisor_route")
    graph.add_conditional_edges(
        "advisor_route", nodes.route_after_skeptic,
        {"sentinel": "sentinel", "oracle": "oracle", "end": END},
    )
    graph.add_edge("oracle", "advisor_recommend")
    graph.add_edge("advisor_recommend", END)
    return graph.compile()


def build_qa_graph() -> CompiledStateGraph:
    graph = StateGraph(PipelineState)
    graph.add_node("advisor_plan", nodes._as_agent("advisor", qa.plan_question))
    graph.add_node("advisor_gather", nodes._as_agent("advisor", qa.gather_context))
    graph.add_node("advisor_answer", nodes._as_agent("advisor", qa.compose_answer))
    graph.add_edge(START, "advisor_plan")
    graph.add_edge("advisor_plan", "advisor_gather")
    graph.add_edge("advisor_gather", "advisor_answer")
    graph.add_edge("advisor_answer", END)
    return graph.compile()
