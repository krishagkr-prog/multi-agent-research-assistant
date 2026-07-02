from typing import Dict, Any
from src.common.config import settings
from src.common.logging_utils import setup_logger

logger = setup_logger("synthesizer_agent")


def _get_llm():
    from langchain_community.chat_models import ChatOllama
    return ChatOllama(model=settings.LLM_MODEL_NAME, base_url="http://localhost:11434")


def synthesizer_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Drafts a cited answer using retrieved documents."""
    docs = state.get("retrieved_documents", [])
    query = state["query"]
    critique = state.get("critique", "")
    logger.info("Synthesizer drafting answer.")

    context = "\n\n".join(
        f"[Source ID: {d.get('chunk_id','unknown')}]\n{d.get('content', d.get('text',''))}"
        for d in docs
    )

    try:
        from langchain_core.prompts import ChatPromptTemplate
        system = (
            "You are a Research Synthesizer. Answer using ONLY the context provided. "
            "Include [Source ID: X] citations for every claim. "
            + (f"Address this critique: {critique}" if critique else "")
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", system),
            ("user", "Query: {query}\n\nContext:\n{context}")
        ])
        response = (prompt | _get_llm()).invoke({"query": query, "context": context})
        hypothesis = response.content
    except Exception as e:
        logger.warning(f"Synthesizer LLM failed ({e}), using fallback.")
        hypothesis = f"[Mock Synthesis] Unable to generate answer. Context had {len(docs)} documents."

    return {"current_hypothesis": hypothesis, "next_node": "verifier"}
