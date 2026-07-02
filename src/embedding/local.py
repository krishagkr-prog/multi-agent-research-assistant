from typing import List
from src.embedding.base import BaseEmbedder
from src.common.logging_utils import setup_logger

logger = setup_logger("local_embedder")

class LocalEmbedder(BaseEmbedder):
    """Uses sentence-transformers for local embedding generation."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        logger.info(f"LocalEmbedder loaded model: {model_name}")

    def embed_text(self, text: str) -> List[float]:
        return self.model.encode(text, convert_to_numpy=True).tolist()

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, convert_to_numpy=True).tolist()
