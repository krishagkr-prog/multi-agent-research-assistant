from typing import Dict, Any
from src.agentic.state import AgentState
from src.common.config import settings
from src.common.logging_utils import setup_logger

logger = setup_logger("planner_agent")


def _get_llm():
    from langchain_community.chat_models import ChatOllama
    return ChatOllama(model=settings.LLM_MODEL_NAME, base_url="http://localhost:11434")


def plan_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Decomposes the research query into sub-questions."""
    query = state["query"]
    logger.info(f"Planner processing: {query}")

    try:
        from langchain_core.prompts import ChatPromptTemplate
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert Research Planner. Break the query into 2-3 specific sub-questions, one per line. Output ONLY the questions."),
            ("user", "Query: {query}")
        ])
        response = (prompt | _get_llm()).invoke({"query": query})
        lines = [line.strip("- *0123456789. ") for line in response.content.strip().split("\n") if line.strip()]
        sub_questions = lines if lines else [query]
    except Exception as e:
        logger.warning(f"Planner LLM failed ({e}), using original query.")
        sub_questions = [query]

    return {"sub_questions": sub_questions, "current_plan_step": 0, "next_node": "retriever"}
