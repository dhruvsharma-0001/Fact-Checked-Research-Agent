"""Wires the four nodes into a LangGraph graph with a critique -> research
revision loop, capped by max_revisions so it can never loop forever.
"""

from langgraph.graph import StateGraph, END

from nodes import critique, plan, research, write
from state import ResearchState


def _should_continue(state: ResearchState) -> str:
    has_flags = len(state.get("critic_flags", [])) > 0
    under_limit = state.get("revision_count", 0) < state.get("max_revisions", 2)
    return "research" if (has_flags and under_limit) else "write"


def build_graph():
    """Compile and return the fact-checked research StateGraph workflow."""
    graph = StateGraph(ResearchState)

    graph.add_node("plan", plan)
    graph.add_node("research", research)
    graph.add_node("critique", critique)
    graph.add_node("write", write)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "research")
    graph.add_edge("research", "critique")
    graph.add_conditional_edges("critique", _should_continue, {"research": "research", "write": "write"})
    graph.add_edge("write", END)

    return graph.compile()
