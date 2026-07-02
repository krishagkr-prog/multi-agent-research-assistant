from langgraph.graph import StateGraph, END
from src.agentic.agents.planner import plan_node
from src.agentic.agents.retriever_node import retriever_node
from src.agentic.agents.critic import critic_node
from src.agentic.agents.synthesizer import synthesizer_node
from src.agentic.agents.verifier import verifier_node
from src.common.logging_utils import setup_logger

logger = setup_logger("graph")


def _route(state: dict) -> str:
    """Route to next node based on state, with loop protection."""
    if state.get("iteration_count", 0) > 5:
        return END
    nxt = state.get("next_node", "END")
    return nxt if nxt != "END" else END


def _increment_iteration(state: dict) -> dict:
    """Wrapper that increments iteration count to prevent infinite loops."""
    return {"iteration_count": state.get("iteration_count", 0) + 1}


def build_graph():
    """
    Builds and compiles the Multi-Agent LangGraph.

    Flow:
        Planner → Retriever (loops per sub-question) → Critic → Synthesizer → Verifier → END
    """
    wf = StateGraph(dict)

    # Register nodes
    wf.add_node("planner", plan_node)
    wf.add_node("retriever", retriever_node)
    wf.add_node("critic", critic_node)
    wf.add_node("synthesizer", synthesizer_node)
    wf.add_node("verifier", verifier_node)

    # Entry point
    wf.set_entry_point("planner")

    # Conditional edges — each node sets state["next_node"]
    reachable = {"retriever": "retriever", "critic": "critic", END: END}
    wf.add_conditional_edges("planner", _route, {**reachable, "synthesizer": "synthesizer"})
    wf.add_conditional_edges("retriever", _route, reachable)
    wf.add_conditional_edges("critic", _route, {"synthesizer": "synthesizer", END: END})
    wf.add_conditional_edges("synthesizer", _route, {"verifier": "verifier", END: END})
    wf.add_conditional_edges("verifier", _route, {"retriever": "retriever", "synthesizer": "synthesizer", END: END})

    app = wf.compile()
    logger.info("Multi-Agent graph compiled successfully.")
    return app
