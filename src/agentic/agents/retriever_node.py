from typing import Dict, Any
from src.common.logging_utils import setup_logger

logger = setup_logger("retriever_node")

_GLOBAL_RETRIEVER = None


def set_retriever(retriever):
    global _GLOBAL_RETRIEVER
    _GLOBAL_RETRIEVER = retriever


def retriever_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Retrieves documents for the current sub-question."""
    sub_questions = state.get("sub_questions", [state["query"]])
    idx = state.get("current_plan_step", 0)

    if idx >= len(sub_questions):
        return {"next_node": "critic"}

    q = sub_questions[idx]
    logger.info(f"Retrieving for sub-question [{idx}]: {q}")

    new_docs = []
    if _GLOBAL_RETRIEVER:
        try:
            new_docs = _GLOBAL_RETRIEVER.retrieve(q, top_k=3)
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")

    existing_ids = {d.get("chunk_id") for d in state.get("retrieved_documents", [])}
    unique = [d for d in new_docs if d.get("chunk_id") not in existing_ids]
    updated_docs = state.get("retrieved_documents", []) + unique

    next_idx = idx + 1
    next_node = "retriever" if next_idx < len(sub_questions) else "critic"
    return {"retrieved_documents": updated_docs, "current_plan_step": next_idx, "next_node": next_node}
