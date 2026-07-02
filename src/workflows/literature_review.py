from typing import Dict, Any
from src.agentic.graph import build_graph
from src.agentic.agents.retriever_node import set_retriever
from src.common.logging_utils import setup_logger

logger = setup_logger("literature_review")


class LiteratureReviewWorkflow:
    """End-to-end literature review using the Multi-Agent graph."""

    def __init__(self, retriever=None):
        if retriever:
            set_retriever(retriever)
        self.app = build_graph()

    def run(self, topic: str) -> Dict[str, Any]:
        logger.info(f"Starting literature review: {topic}")
        initial = {
            "query": f"Conduct a comprehensive literature review on: {topic}",
            "sub_questions": [],
            "current_plan_step": 0,
            "retrieved_documents": [],
            "critique": None,
            "contradictions_found": False,
            "current_hypothesis": None,
            "verified_answer": None,
            "missing_citations": False,
            "next_node": None,
            "iteration_count": 0,
        }
        final = self.app.invoke(initial)
        logger.info("Literature review complete.")
        return {
            "topic": topic,
            "final_review": final.get("verified_answer") or "",
            "sub_questions": final.get("sub_questions") or [],
            "documents_used": len(final.get("retrieved_documents", [])),
        }
