from __future__ import annotations

from src.orchestration.state import AgentState


class GeneratorAgent:
    def run(self, state: AgentState) -> AgentState:
        retrieved_context = state.get("retrieved_context") or []

        if len(retrieved_context) == 0:
            draft_response = (
                "I could not find enough retrieved evidence to answer this query reliably."
            )
            return {
                "draft_response": draft_response,
                "final_response": draft_response,
            }

        evidence_lines = [
            f"[{index}] {result.text.strip()}"
            for index, result in enumerate(retrieved_context, start=1)
        ]

        draft_response = (
            "Based on the retrieved evidence:\n\n"
            + "\n\n".join(evidence_lines)
            + "\n\nSummary:\n"
            + self._build_summary(retrieved_context[0].text)
        )

        return {
            "draft_response": draft_response,
            "final_response": draft_response,
        }

    @staticmethod
    def _build_summary(text: str) -> str:
        cleaned = " ".join(text.strip().split())
        if len(cleaned) <= 320:
            return cleaned
        return f"{cleaned[:317]}..."
