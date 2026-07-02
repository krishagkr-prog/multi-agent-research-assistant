import os
import chromadb
from typing import List, Dict, Any, Optional
from src.vector_store.base import BaseVectorStore
from src.common.logging_utils import setup_logger

logger = setup_logger("chroma_store")


class ChromaVectorStore(BaseVectorStore):
    """Persistent vector store using ChromaDB with cosine similarity."""

    def __init__(self, collection_name: str = "research_papers", persist_directory: str = "./data/chroma_db"):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info(f"ChromaVectorStore ready at '{self.persist_directory}' — collection: '{self.collection_name}'")

    def add_vectors(self, ids: List[str], vectors: List[List[float]], payloads: List[Dict[str, Any]]) -> bool:
        if not ids:
            return True
        try:
            documents, metadatas = [], []
            for payload in payloads:
                documents.append(payload.get("text", payload.get("content", "")))
                meta = {k: (v if isinstance(v, (str, int, float, bool)) else str(v) if v is not None else "")
                        for k, v in payload.items()}
                metadatas.append(meta)
            self.collection.add(ids=ids, embeddings=vectors, metadatas=metadatas, documents=documents)
            logger.info(f"Added {len(ids)} vectors to ChromaDB.")
            return True
        except Exception as e:
            logger.error(f"ChromaDB add failed: {e}")
            return False

    def search(self, vector: List[float], top_k: int = 5, filter_dict: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        try:
            kwargs: Dict[str, Any] = {"query_embeddings": [vector], "n_results": top_k}
            if filter_dict:
                kwargs["where"] = filter_dict
            results = self.collection.query(**kwargs)
            if not results["ids"] or not results["ids"][0]:
                return []
            out = []
            for i, rid in enumerate(results["ids"][0]):
                item: Dict[str, Any] = {
                    "id": rid,
                    "chunk_id": rid,
                    "score": 1.0 - results["distances"][0][i],
                }
                if results["metadatas"] and results["metadatas"][0]:
                    item.update(results["metadatas"][0][i])
                if results["documents"] and results["documents"][0]:
                    item["text"] = results["documents"][0][i]
                out.append(item)
            return out
        except Exception as e:
            logger.error(f"ChromaDB search failed: {e}")
            return []

    def save(self) -> bool:
        return True  # PersistentClient auto-saves

    def load(self) -> bool:
        return True  # PersistentClient auto-loads
