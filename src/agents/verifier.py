from __future__ import annotations

from src.orchestration.state import AgentState


class VerifierAgent:
    def run(self, state: AgentState) -> AgentState:
        retrieved_context = state.get("retrieved_context", [])
        response = state.get("draft_response") or state.get("final_response", "")

        has_context = len(retrieved_context) > 0
        has_response = bool(response.strip())
        reference_evidence = "[1]" in response

        verified = has_context and has_response and reference_evidence
        if verified:
            final_response = response
        else:
            final_response = (
                "I cannot provide a verified answer because the response is not "
                "sufficiently grounded in retreived evidence."
            )

        return {
            "verified": verified,
            "final_response": final_response,
        }
