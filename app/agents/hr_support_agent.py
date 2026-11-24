from typing import Any

from app.agents.rag_knowledge_agent import RAGKnowledgeAgent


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

    def answer(self, question: str) -> dict[str, Any]:
        return self.knowledge_agent.answer(
            question,
            category="hr",
            instructions=self._INSTRUCTIONS,
        )
