from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class AgentState(BaseModel):
    """Shared memory passed between all LangGraph agents."""

    # Input
    query: str = Field(description="Original user query.")

    # Planner outputs
    sub_questions: List[str] = Field(default_factory=list)
    current_plan_step: int = Field(default=0)

    # Retriever outputs
    retrieved_documents: List[Dict[str, Any]] = Field(default_factory=list)

    # Critic outputs
    critique: Optional[str] = Field(default=None)
    contradictions_found: bool = Field(default=False)

    # Synthesizer outputs
    current_hypothesis: Optional[str] = Field(default=None)

    # Verifier outputs
    verified_answer: Optional[str] = Field(default=None)
    missing_citations: bool = Field(default=False)

    # Graph control
    next_node: Optional[str] = Field(default=None)
    iteration_count: int = Field(default=0)
