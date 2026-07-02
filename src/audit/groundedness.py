import re
from typing import List, Dict, Any


class GroundednessAuditor:
    """Checks whether a generated answer is grounded in the retrieved context."""

    @staticmethod
    def audit_groundedness(answer: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        cited_ids = set(re.findall(r"\[Source ID:\s*([^\]]+)\]", answer))
        chunk_ids = {c.get("chunk_id", "") for c in chunks}
        valid = cited_ids & chunk_ids
        invalid = cited_ids - chunk_ids

        score = len(valid) / max(len(cited_ids), 1) if cited_ids else 0.0
        status = "PASS" if score >= 0.8 else "FAIL"

        return {
            "groundedness_score": round(score, 4),
            "cited_ids": list(cited_ids),
            "valid_citations": list(valid),
            "invalid_citations": list(invalid),
            "overall_status": status
        }
