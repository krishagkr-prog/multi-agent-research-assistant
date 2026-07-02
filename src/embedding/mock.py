import hashlib
import math
from typing import List
from src.embedding.base import BaseEmbedder

class MockEmbedder(BaseEmbedder):
    """Deterministic mock embedder for testing (no GPU/model required)."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension

    def embed_text(self, text: str) -> List[float]:
        seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32)
        vec = []
        for i in range(self.dimension):
            val = math.sin(seed + i) * math.cos(seed * i + 1)
            vec.append(val)
        # Normalize
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_text(t) for t in texts]
