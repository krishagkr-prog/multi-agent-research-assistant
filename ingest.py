import os
import uuid
from pathlib import Path
from src.common.config import settings
from src.ingestion.parser import PDFParser
from src.ingestion.chunker import ChunkGenerator
from src.pipeline import RAGPipeline
from src.metadata import manager as db_manager
from src.common.logging_utils import setup_logger

logger = setup_logger("ingest_cli")


def ingest_all_pdfs():
    pipeline = RAGPipeline()
    raw_dir = Path(settings.RAW_DATA_DIR)
    
    pdf_files = list(raw_dir.glob("*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDF files found in raw directory: {raw_dir.absolute()}")
        logger.info("Please place one or more scientific PDF papers inside 'data/raw/' and re-run this script.")
        return

    logger.info(f"Found {len(pdf_files)} PDF(s) to process.")

    for pdf_path in pdf_files:
        doc_id = str(uuid.uuid4())
        filename = pdf_path.name
        logger.info(f"Processing: {filename} (ID: {doc_id})")

        # 1. Parse PDF
        blocks = PDFParser.parse(str(pdf_path))
        if not blocks:
            logger.warning(f"Skipping {filename} — no text blocks extracted.")
            continue

        # 2. Add metadata record to SQLite DB
        db_manager.add_document({
            "id": doc_id,
            "title": filename.replace(".pdf", "").replace("_", " "),
            "authors": "Unknown",
            "publication_year": 2024,
            "venue": "Preprint",
            "arxiv_id": "",
            "doi": "",
            "abstract": "",
            "file_path": str(pdf_path),
            "status": "ingested"
        })

        # 3. Generate semantic overlapping chunks
        doc_meta = {
            "paper": filename.replace(".pdf", "").replace("_", " "),
            "authors": "Unknown",
            "year": 2024
        }
        chunks = ChunkGenerator.generate_chunks(doc_id, blocks, doc_metadata=doc_meta)
        if not chunks:
            logger.warning(f"No chunks generated for {filename}.")
            continue

        # 4. Ingest into ChromaDB
        success = pipeline.ingest_chunks(chunks)
        if success:
            logger.info(f"Successfully ingested {len(chunks)} chunks from '{filename}'.")
        else:
            logger.error(f"Failed to save chunks from '{filename}' into vector store.")


if __name__ == "__main__":
    ingest_all_pdfs()
