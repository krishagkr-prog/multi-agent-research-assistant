from typing import Dict, Any, List, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.common.config import settings
from src.common.logging_utils import setup_logger

logger = setup_logger("chunker")


class ChunkGenerator:
    """Splits parsed document blocks into semantically meaningful, overlapping chunks."""

    @classmethod
    def generate_chunks(
        cls,
        document_id: str,
        blocks: List[Dict[str, Any]],
        chunk_size: int = settings.CHUNK_SIZE,
        chunk_overlap: int = settings.CHUNK_OVERLAP,
        doc_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        logger.info(f"Chunking doc {document_id} — size={chunk_size}, overlap={chunk_overlap}")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ".", " ", ""]
        )

        chunks, chunk_idx, active_section, current_page = [], 0, "Abstract", 1

        for block in blocks:
            content = block.get("content", "").strip()
            if not content:
                continue
            current_page = block.get("page_number", current_page)
            if block.get("is_header", False):
                active_section = content
                continue
            for piece in splitter.split_text(content):
                chunk_data = {
                    "chunk_id": f"{document_id}_chunk_{chunk_idx:04d}",
                    "document_id": document_id,
                    "page_number": current_page,
                    "section_header": active_section,
                    "content": piece,
                    "token_count": len(piece.split()),
                    "embedding_model": settings.EMBEDDING_MODEL
                }
                if doc_metadata:
                    chunk_data.update(doc_metadata)
                chunks.append(chunk_data)
                chunk_idx += 1

        logger.info(f"Generated {len(chunks)} chunks for doc {document_id}")
        return chunks
