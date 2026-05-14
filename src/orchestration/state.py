from __future__ import annotations

from typing import TypedDict

from src.retrieval.schemas import RetrievalResult


class AgentState(TypedDict, total=False):
    query: str
    retrieved_context: list[RetrievalResult]
    draft_response: str
    verified: bool
    final_response: str
