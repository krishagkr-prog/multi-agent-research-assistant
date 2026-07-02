from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional



class BaseVectorStore(ABC):
    """Abstract base class for vector stores."""

    @abstractmethod
    def add_vectors(self, ids: List[str], vectors: List[List[float]], payloads: List[Dict[str, Any]]) -> bool:
        pass

    @abstractmethod
    def search(self, vector: List[float], top_k: int = 5, filter_dict: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    def save(self) -> bool:
        pass

    @abstractmethod
    def load(self) -> bool:
        pass
