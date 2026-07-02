from typing import List, Dict, Any, Optional
from src.embedding.base import BaseEmbedder
from src.vector_store.base import BaseVectorStore
from src.common.logging_utils import setup_logger

logger = setup_logger("hybrid_retriever")


class HybridRetriever:
    """Two-stage retrieval: dense vector search → optional cross-encoder reranking."""

    def __init__(self, embedder: BaseEmbedder, vector_store: BaseVectorStore, reranker=None):
        self.embedder = embedder
        self.vector_store = vector_store
        self.reranker = reranker  # sentence_transformers.CrossEncoder instance (optional)

    def retrieve(self, query: str, top_k: int = 5, filter_dict: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        logger.info(f"Retrieving for query: '{query}' top_k={top_k}")

        # Stage 1: Dense retrieval (fetch 3× to give reranker more candidates)
        query_vector = self.embedder.embed_text(query)
        candidates = self.vector_store.search(query_vector, top_k=top_k * 3, filter_dict=filter_dict)
        logger.info(f"Dense search returned {len(candidates)} candidates")

        # Stage 2: Rerank (if reranker provided)
        if self.reranker and candidates:
            try:
                pairs = [[query, c.get("text", c.get("content", ""))] for c in candidates]
                scores = self.reranker.predict(pairs)
                for idx, c in enumerate(candidates):
                    c["rerank_score"] = float(scores[idx])
                candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
                logger.info("Reranking complete.")
            except Exception as e:
                logger.warning(f"Reranker failed ({e}), using dense scores.")

        return candidates[:top_k]
