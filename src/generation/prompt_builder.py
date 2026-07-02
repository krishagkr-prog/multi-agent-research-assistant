from typing import List, Dict, Any


class PromptBuilder:
    SYSTEM_INSTRUCTIONS = (
        "You are an expert AI Research Assistant. "
        "Answer only using the provided context. "
        "Every claim must include an inline citation like [Source ID: X]. "
        "If the context does not contain the answer, say 'Insufficient information in the knowledge base.'"
    )

    @staticmethod
    def build_prompt(query: str, chunks: List[Dict[str, Any]]) -> str:
        context_parts = []
        for c in chunks:
            cid = c.get("chunk_id", "unknown")
            text = c.get("content", c.get("text", ""))
            context_parts.append(f"[Source ID: {cid}]\n{text}")
        context = "\n\n".join(context_parts)
        return f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
