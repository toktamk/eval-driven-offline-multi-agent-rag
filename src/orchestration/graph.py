from __future__ import annotations

from typing import Any

from langgraph.graph import END, StateGraph

from src.agents.generator import GeneratorAgent
from src.agents.planner import PlannerAgent
from src.agents.retriever import RetrieverAgent
from src.agents.verifier import VerifierAgent
from src.orchestration.state import AgentState
from src.retrieval.hybrid import HybridRetriever


def build_agent_graph(retriever: HybridRetriever) -> Any:
    workflow = StateGraph[AgentState](AgentState)

    workflow.add_node("planner", PlannerAgent().run)
    workflow.add_node("retriever", RetrieverAgent(retriever=retriever).run)
    workflow.add_node("generator", GeneratorAgent().run)
    workflow.add_node("verifier", VerifierAgent().run)

    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "retriever")
    workflow.add_edge("retriever", "generator")
    workflow.add_edge("generator", "verifier")
    workflow.add_edge("verifier", END)

    return workflow.compile()
