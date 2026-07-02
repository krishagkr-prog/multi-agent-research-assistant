import re
from typing import Dict, Any
from src.common.logging_utils import setup_logger

logger = setup_logger("verifier_agent")


def verifier_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Checks that every claim in the hypothesis has a [Source ID: X] citation."""
    hypothesis = state.get("current_hypothesis", "")
    docs = state.get("retrieved_documents", [])
    logger.info("Verifier checking citations.")

    cited = set(re.findall(r"\[Source ID:\s*([^\]]+)\]", hypothesis))
    known_ids = {d.get("chunk_id", "") for d in docs}
    invalid = cited - known_ids
    missing_citations = bool(invalid) or not cited

    if missing_citations:
        verified = f"[UNVERIFIED — missing or invalid citations: {invalid}]\n\n{hypothesis}"
    else:
        verified = hypothesis

    logger.info(f"Verifier: {'FAIL' if missing_citations else 'PASS'} — cited={cited}, invalid={invalid}")
    return {"verified_answer": verified, "missing_citations": missing_citations, "next_node": "END"}
