from __future__ import annotations

from src.orchestration.state import AgentState
from src.retrieval.hybrid import HybridRetriever


class RetrieverAgent:
    def __init__(self, retriever: HybridRetriever, top_k: int = 3) -> None:
        self.retriever = retriever
        self.top_k = top_k

    def run(self, state: AgentState) -> AgentState:
        query = state["query"]
        retrieved_context = self.retriever.search(query=query, top_k=self.top_k)

        return {
            "retrieved_context": retrieved_context,
        }
