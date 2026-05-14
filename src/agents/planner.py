from __future__ import annotations

from src.orchestration.state import AgentState


class PlannerAgent:
    def run(self, state: AgentState) -> AgentState:
        query = state["query"].strip()
        if not query:
            return {
                "final_response": "Query is empty",
                "verified": False,
            }
        return {}
