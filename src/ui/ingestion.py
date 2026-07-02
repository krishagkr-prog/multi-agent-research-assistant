import os
import uuid
import sqlite3
from pathlib import Path
import streamlit as st
import pandas as pd
from src.common.config import settings
from src.ingestion.parser import PDFParser
from src.ingestion.chunker import ChunkGenerator
from src.metadata import manager as db_manager


def get_all_documents() -> pd.DataFrame:
    """Retrieves all registered documents from SQLite database as a pandas DataFrame."""
    try:
        conn = sqlite3.connect(str(settings.DB_PATH))
        df = pd.read_sql_query("SELECT id, title, authors, publication_year, venue, status FROM documents", conn)
        conn.close()
        return df
    except Exception:
        return pd.DataFrame(columns=["id", "title", "authors", "publication_year", "venue", "status"])


def ingest_uploaded_pdf(pdf_file, pipeline) -> str:
    """Saves and indexes an uploaded scientific PDF paper."""
    raw_dir = Path(settings.RAW_DATA_DIR)
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    file_path = raw_dir / pdf_file.name
    with open(file_path, "wb") as f:
        f.write(pdf_file.getbuffer())

    doc_id = str(uuid.uuid4())
    filename = pdf_file.name

    # 1. Parse PDF
    blocks = PDFParser.parse(str(file_path))
    if not blocks:
        return "Failed to extract text blocks from PDF."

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
        "file_path": str(file_path),
        "status": "ingested"
    })

    # 3. Generate semantic overlapping chunks with rich metadata
    doc_meta = {
        "paper": filename.replace(".pdf", "").replace("_", " "),
        "authors": "Unknown",
        "year": 2024
    }
    chunks = ChunkGenerator.generate_chunks(doc_id, blocks, doc_metadata=doc_meta)
    if not chunks:
        return "Failed to generate semantic overlapping chunks."

    # 4. Ingest into ChromaDB
    success = pipeline.ingest_chunks(chunks)
    if success:
        return f"Successfully indexed {len(chunks)} chunks from '{filename}'."
    else:
        return f"Failed to save chunks from '{filename}' into vector database."


def render_ingestion(pipeline):
    st.markdown("## 📥 Document Ingestion")
    st.markdown(
        "Upload scientific papers in PDF format. The ingestion pipeline will parse the text layout, "
        "apply semantic overlapping chunking, and register the embeddings directly into ChromaDB."
    )

    # 1. File Upload
    st.markdown("### 📤 Upload PDF Publications")
    uploaded_file = st.file_uploader("Select a PDF paper:", type="pdf")
    
    if uploaded_file is not None:
        if st.button("Index and Store Document", type="primary", use_container_width=True):
            with st.spinner("Processing PDF: parsing blocks, chunking, and embedding..."):
                msg = ingest_uploaded_pdf(uploaded_file, pipeline)
                st.success(msg)

    st.markdown("---")

    # 2. Ingested Documents List
    st.markdown("### 📚 Ingested Documents Registry")
    df_docs = get_all_documents()
    
    if not df_docs.empty:
        st.dataframe(
            df_docs.rename(columns={
                "id": "Doc ID",
                "title": "Title",
                "authors": "Authors",
                "publication_year": "Year",
                "venue": "Venue",
                "status": "Status"
            }),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No documents registered in metadata database yet.")
