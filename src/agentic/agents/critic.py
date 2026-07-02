from typing import Dict, Any
from src.common.config import settings
from src.common.logging_utils import setup_logger

logger = setup_logger("critic_agent")


def _get_llm():
    from langchain_community.chat_models import ChatOllama
    return ChatOllama(model=settings.LLM_MODEL_NAME, base_url="http://localhost:11434")


def critic_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Checks retrieved documents for contradictions before synthesis."""
    docs = state.get("retrieved_documents", [])
    query = state["query"]
    logger.info("Critic agent evaluating context.")

    if not docs:
        return {"critique": "No documents retrieved.", "contradictions_found": True, "next_node": "synthesizer"}

    context = "\n\n".join(f"[{i+1}] {d.get('content','')[:300]}" for i, d in enumerate(docs))

    try:
        from langchain_core.prompts import ChatPromptTemplate
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a Research Critic. Review the context for contradictions or insufficiency. Reply 'PASS' or 'FAIL: <reason>'."),
            ("user", "Query: {query}\n\nContext:\n{context}")
        ])
        response = (prompt | _get_llm()).invoke({"query": query, "context": context})
        content = response.content.strip().upper()
        contradictions = "FAIL" in content
    except Exception as e:
        logger.warning(f"Critic LLM failed ({e}), defaulting PASS.")
        content = "PASS (LLM unavailable)"
        contradictions = False

    return {"critique": content, "contradictions_found": contradictions, "next_node": "synthesizer"}
