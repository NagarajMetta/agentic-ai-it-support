from typing import Any

from app.agents.rag_knowledge_agent import RAGKnowledgeAgent
from app.observability import traced_span


class HRSupportAgent:
    """Answer HR support questions using HR-category knowledge."""

    _INSTRUCTIONS = (
        "You are the SmartDesk AI HR Support Agent. Provide clear, "
        "practical HR guidance grounded in the supplied evidence."
    )

    def __init__(
        self, knowledge_agent: RAGKnowledgeAgent | None = None
    ) -> None:
        self.knowledge_agent = (
            knowledge_agent
            if knowledge_agent is not None
            else RAGKnowledgeAgent()
        )

    @traced_span(
        "agent.answer",
        kind="agent",
        agent_name="HRSupportAgent",
    )
    def answer(self, question: str) -> dict[str, Any]:
        return self.knowledge_agent.answer(
            question,
            category="hr",
            instructions=self._INSTRUCTIONS,
        )

    def answer_with_outcome(self, question: str) -> dict[str, Any]:
        """Return the typed shared-RAG outcome when the knowledge agent supports it."""
        return self.knowledge_agent.answer_with_outcome(
            question,
            category="hr",
            instructions=self._INSTRUCTIONS,
        )
