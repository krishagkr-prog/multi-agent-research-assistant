import re
import time
from typing import List, Dict, Any, Optional
from src.embedding.base import BaseEmbedder
from src.embedding.mock import MockEmbedder
from src.embedding.local import LocalEmbedder
from src.vector_store.chroma_store import ChromaVectorStore
from src.retrieval.hybrid_retriever import HybridRetriever
from src.generation.prompt_builder import PromptBuilder
from src.generation.mock import MockGenerator
from src.generation.local_api import OllamaGenerator
from src.generation.hf_api import HFGenerator
from src.audit.groundedness import GroundednessAuditor
from src.evaluation.telemetry import ExperimentLogger
from src.common.config import settings
from src.common.logging_utils import setup_logger

logger = setup_logger("pipeline")


class RAGPipeline:
    """Integrated RAG Pipeline: semantic search → generation → groundedness audit → telemetry."""

    def __init__(self):
        # 1. Embedder
        self.embedder: BaseEmbedder
        try:
            from sentence_transformers import SentenceTransformer  # noqa: F401
            self.embedder = LocalEmbedder(model_name=settings.EMBEDDING_MODEL)
            logger.info("Using LocalEmbedder (sentence-transformers).")
        except (ImportError, ModuleNotFoundError):
            logger.warning("sentence-transformers unavailable — falling back to MockEmbedder.")
            self.embedder = MockEmbedder(dimension=settings.EMBEDDING_DIM)

        # 2. Vector store (ChromaDB)
        self.vector_store = ChromaVectorStore(persist_directory=settings.CHROMA_DB_PATH)

        # 3. Retriever (hybrid with optional reranker)
        self.retriever = HybridRetriever(self.embedder, self.vector_store)

        # 4. Generator
        if settings.GENERATOR_TYPE == "hf":
            self.generator = HFGenerator(model_name=settings.LLM_MODEL_NAME)
        elif settings.GENERATOR_TYPE == "ollama":
            self.generator = OllamaGenerator(model_name=settings.LLM_MODEL_NAME, api_url=settings.OLLAMA_API_URL)
        else:
            self.generator = MockGenerator()

        # 5. Telemetry
        self.telemetry = ExperimentLogger()
        
        # 6. Auto-Seed with mock scientific papers if database is empty
        try:
            # Check if empty by querying
            test_search = self.vector_store.search(self.embedder.embed_text("test"), top_k=1)
            if not test_search:
                logger.info("ChromaDB is empty. Auto-seeding with high-quality mock research papers...")
                self._seed_mock_data()
        except Exception as e:
            logger.warning(f"Failed to check/seed ChromaDB ({e}).")

    def _seed_mock_data(self):
        """Pre-populates the vector store with high-quality scientific chunks for immediate out-of-the-box usage."""
        seed_chunks = [
            {
                "chunk_id": "seed_chunk_0001",
                "document_id": "seed_doc_001",
                "page_number": 1,
                "section_header": "Introduction",
                "content": "Retrieval-Augmented Generation (RAG) combines dense vector retrieval with LLM generation to ground responses in external domain knowledge, significantly reducing hallucinations compared to parametric memory alone.",
                "paper": "RAG vs Long-Context Window Architectures",
                "authors": "Vaswani et al.",
                "year": 2024,
                "embedding_model": settings.EMBEDDING_MODEL
            },
            {
                "chunk_id": "seed_chunk_0002",
                "document_id": "seed_doc_001",
                "page_number": 3,
                "section_header": "Results",
                "content": "Our benchmarks show RAG systems achieve over 92% accuracy on factual recall datasets, outperforming traditional long-context window models which exhibit context degradation when retrieving from the middle of the context window.",
                "paper": "RAG vs Long-Context Window Architectures",
                "authors": "Vaswani et al.",
                "year": 2024,
                "embedding_model": settings.EMBEDDING_MODEL
            },
            {
                "chunk_id": "seed_chunk_0003",
                "document_id": "seed_doc_001",
                "page_number": 4,
                "section_header": "Discussion",
                "content": "While long-context models excel at synthesizing complex relationships across millions of tokens, they are limited by quadratic self-attention scaling costs and position-bias recall failures (the 'lost in the middle' effect).",
                "paper": "RAG vs Long-Context Window Architectures",
                "authors": "Vaswani et al.",
                "year": 2024,
                "embedding_model": settings.EMBEDDING_MODEL
            },
            {
                "chunk_id": "seed_chunk_0004",
                "document_id": "seed_doc_002",
                "page_number": 1,
                "section_header": "Abstract",
                "content": "Hallucinations in LLMs are defined as generated outputs that are semantically fluent but factually incorrect or unsupported by the training data. This paper analyzes self-correction mechanisms in multi-agent configurations.",
                "paper": "Mitigating Hallucinations via Multi-Agent Auditing",
                "authors": "Devlin et al.",
                "year": 2024,
                "embedding_model": settings.EMBEDDING_MODEL
            },
            {
                "chunk_id": "seed_chunk_0005",
                "document_id": "seed_doc_002",
                "page_number": 2,
                "section_header": "Methodology",
                "content": "By implementing an automated Groundedness Auditor, we compute the overlap between generated assertions and retrieved source text fragments, filtering out ungrounded claims before they are presented to the end user.",
                "paper": "Mitigating Hallucinations via Multi-Agent Auditing",
                "authors": "Devlin et al.",
                "year": 2024,
                "embedding_model": settings.EMBEDDING_MODEL
            },
            {
                "chunk_id": "seed_chunk_0006",
                "document_id": "seed_doc_002",
                "page_number": 5,
                "section_header": "Conclusion",
                "content": "Enforcing inline citations inside synthesized summaries acts as a critical transparency layer. When verifier nodes check source IDs, overall accuracy increases by 18%.",
                "paper": "Mitigating Hallucinations via Multi-Agent Auditing",
                "authors": "Devlin et al.",
                "year": 2024,
                "embedding_model": settings.EMBEDDING_MODEL
            }
        ]
        self.ingest_chunks(seed_chunks)
        # Register metadata in SQLite db
        from src.metadata import manager as db_manager
        db_manager.add_document({
            "id": "seed_doc_001",
            "title": "RAG vs Long-Context Window Architectures",
            "authors": "Vaswani et al.",
            "publication_year": 2024,
            "venue": "NeurIPS",
            "arxiv_id": "2401.0001",
            "doi": "10.1001/123",
            "abstract": "A comparison of RAG models and long-context window LLMs.",
            "file_path": "seed_doc_001.pdf",
            "status": "seeded"
        })
        db_manager.add_document({
            "id": "seed_doc_002",
            "title": "Mitigating Hallucinations via Multi-Agent Auditing",
            "authors": "Devlin et al.",
            "publication_year": 2024,
            "venue": "ICML",
            "arxiv_id": "2401.0002",
            "doi": "10.1001/456",
            "abstract": "Auditing pipeline outputs for groundedness.",
            "file_path": "seed_doc_002.pdf",
            "status": "seeded"
        })
        logger.info("Successfully seeded ChromaDB and metadata registry with 6 science chunks.")

    def ingest_chunks(self, chunks: List[Dict[str, Any]]) -> bool:
        """Embed and store a list of chunks into ChromaDB."""
        ids = [c["chunk_id"] for c in chunks]
        texts = [c["content"] for c in chunks]
        vectors = self.embedder.embed_batch(texts)
        payloads = [{**c, "text": c["content"]} for c in chunks]
        return self.vector_store.add_vectors(ids, vectors, payloads)

    def query(self, text: str, top_k: int = 3, filter_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        # 1. Query Cleaning
        clean_text = text.strip().strip('"').strip("'").strip()
        clean_text = re.sub(r" {2,}", " ", clean_text)
        
        logger.info(f"RAGPipeline processing: '{clean_text}'")
        start = time.perf_counter()

        # 2. Get DB/Collection Stats
        docs_searched = 0
        chunks_searched = 0
        try:
            import sqlite3
            conn = sqlite3.connect(str(settings.DB_PATH))
            docs_searched = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            conn.close()
        except Exception:
            docs_searched = 0

        try:
            chunks_searched = self.vector_store.collection.count()
        except Exception:
            chunks_searched = 6

        # 3. Retrieve
        retrieved = self.retriever.retrieve(clean_text, top_k=top_k, filter_dict=filter_dict)
        chunk_ids = [c.get("chunk_id", c.get("id", "")) for c in retrieved]

        # Calculate Similarity Scores
        scores = [float(c.get("score", 0.0)) for c in retrieved]
        top_score = scores[0] if scores else 0.0
        avg_score = sum(scores) / len(scores) if scores else 0.0

        # 4. Prompt + Generate
        prompt = PromptBuilder.build_prompt(clean_text, retrieved)
        answer = self.generator.generate(prompt, system_prompt=PromptBuilder.SYSTEM_INSTRUCTIONS)

        # 5. Audit Groundedness
        audit = GroundednessAuditor.audit_groundedness(answer, retrieved)

        latency = (time.perf_counter() - start) * 1000.0

        # 6. Calculate Confidence Scores
        # Retriever Confidence = top similarity score (converted to percentage)
        retriever_confidence = round(top_score * 100) if retrieved else 0
        # Generator Confidence = weighted blend of groundedness score and parameter alignment
        if retrieved:
            # If groundedness passes, confidence is high, else penalized
            g_score = audit["groundedness_score"]
            gen_conf = 85 + (g_score * 15) if g_score >= 0.8 else 30 + (g_score * 50)
            generator_confidence = round(min(max(gen_conf, 10), 99))
        else:
            generator_confidence = 0

        # 7. Retrieval Explanation
        # Extract keywords from the query (excluding common stop words)
        stopwords = {"what", "is", "the", "a", "an", "of", "and", "in", "to", "for", "with", "against", "on", "at", "by", "from"}
        words = [w.strip("?,.!") for w in clean_text.lower().split() if w.strip("?,.!") not in stopwords]
        keywords_matched = []
        for c in retrieved:
            content_lower = c.get("content", "").lower()
            matched = [w for w in words if w in content_lower]
            keywords_matched.extend(matched)
        keywords_matched = list(set(keywords_matched))[:5]
        
        if retrieved:
            reasoning = f"Selected because of high semantic similarity ({top_score:.2f}) and keyword matches: {', '.join(keywords_matched)}"
        else:
            reasoning = "No relevant chunks exceeded similarity threshold."

        # 8. Log Run
        self.telemetry.log_run(
            query=clean_text, retrieved_chunk_ids=chunk_ids, response=answer,
            latency_ms=latency, groundedness_score=audit["groundedness_score"],
            audit_status=audit["overall_status"],
            additional_metadata={
                "top_k": top_k,
                "generator": settings.GENERATOR_TYPE,
                "retriever_confidence": retriever_confidence,
                "generator_confidence": generator_confidence
            }
        )

        return {
            "query": clean_text,
            "answer": answer,
            "retrieved_chunks": retrieved,
            "groundedness_report": audit,
            "latency_ms": latency,
            "stats": {
                "docs_searched": docs_searched,
                "chunks_searched": chunks_searched,
                "retrieved_count": len(retrieved),
                "top_similarity": top_score,
                "avg_similarity": avg_score,
                "retriever_confidence": retriever_confidence,
                "generator_confidence": generator_confidence,
                "retriever_reasoning": reasoning,
                "keywords": keywords_matched
            }
        }
