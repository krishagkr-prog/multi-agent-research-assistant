import sqlite3
import streamlit as st
from src.common.config import settings


def get_sqlite_stats() -> dict:
    """Retrieves document count and status from metadata database."""
    stats = {"total_docs": 0, "status": "OFFLINE", "seeded": 0, "ingested": 0}
    try:
        conn = sqlite3.connect(str(settings.DB_PATH))
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM documents")
        stats["total_docs"] = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM documents WHERE status='seeded'")
        stats["seeded"] = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM documents WHERE status='ingested'")
        stats["ingested"] = cursor.fetchone()[0]

        stats["status"] = "ONLINE"
        conn.close()
    except Exception:
        pass
    return stats


def get_chromadb_stats(pipeline) -> dict:
    """Retrieves vector store statistics."""
    stats = {"vector_count": 0, "status": "OFFLINE"}
    try:
        stats["vector_count"] = pipeline.vector_store.collection.count()
        stats["status"] = "ONLINE"
    except Exception:
        pass
    return stats


def render_home(pipeline):
    st.markdown("## 🌌 System Status Dashboard")
    st.markdown(
        "Welcome to the **Multi-Agent Research Assistant (MAR)**. This professional academic workbench "
        "coordinates semantic retrieval, multi-agent critique, synthesis, and real-time groundedness auditing "
        "to assist scientific literature research."
    )

    # 1. Stats and Connection Status Cards
    st.markdown("### 🖥️ Infrastructure Status")
    col1, col2, col3 = st.columns(3)

    db_stats = get_sqlite_stats()
    chroma_stats = get_chromadb_stats(pipeline)

    with col1:
        st.markdown(
            f"<div style='border: 1px solid #d3d3d3; padding: 15px; border-radius: 8px; background-color: #f9f9f9;'>"
            f"<h4>Metadata Registry</h4>"
            f"<p><strong>Database:</strong> SQLite</p>"
            f"<p><strong>Status:</strong> <span style='color: {'green' if db_stats['status']=='ONLINE' else 'red'}'>{db_stats['status']}</span></p>"
            f"<p><strong>Indexed Papers:</strong> {db_stats['total_docs']} ({db_stats['seeded']} seed, {db_stats['ingested']} user)</p>"
            f"</div>",
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"<div style='border: 1px solid #d3d3d3; padding: 15px; border-radius: 8px; background-color: #f9f9f9;'>"
            f"<h4>Vector Store</h4>"
            f"<p><strong>Engine:</strong> ChromaDB</p>"
            f"<p><strong>Status:</strong> <span style='color: {'green' if chroma_stats['status']=='ONLINE' else 'red'}'>{chroma_stats['status']}</span></p>"
            f"<p><strong>Persistent Chunks:</strong> {chroma_stats['vector_count']}</p>"
            f"</div>",
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            f"<div style='border: 1px solid #d3d3d3; padding: 15px; border-radius: 8px; background-color: #f9f9f9;'>"
            f"<h4>Active Generator</h4>"
            f"<p><strong>Engine:</strong> {settings.GENERATOR_TYPE.upper()}</p>"
            f"<p><strong>Model:</strong> {settings.LLM_MODEL_NAME.split('/')[-1]}</p>"
            f"<p><strong>Embedding:</strong> {settings.EMBEDDING_MODEL}</p>"
            f"</div>",
            unsafe_allow_html=True
        )

    # 2. System Overview
    st.markdown("### 🧬 Architecture Overview")
    st.markdown(
        """
        The system executes an automated research lifecycle through an adversarial multi-agent graph:
        * **Query Normalization:** Filters out noise and parses parameters.
        * **Planning:** Synthesizes parallel sub-questions for thorough domain coverage.
        * **Hybrid Retrieval:** Conducts semantic vector search over persistent academic chunks.
        * **Cross-Agent Critique:** Audits the retrieved material for technical contradictions.
        * **Synthesis & Groundedness Audit:** Generates final reports, validating citations with strict source-document validation checks.
        """
    )

    # 3. Quick Actions
    st.markdown("### ⚡ Quick Navigation")
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("🔬 Go to Research Workspace", use_container_width=True):
            st.session_state.page = "Workspace"
            st.rerun()
    with c2:
        if st.button("📥 Import Academic PDFs", use_container_width=True):
            st.session_state.page = "Ingestion"
            st.rerun()
    with c3:
        if st.button("⚙️ Configure Parameters", use_container_width=True):
            st.session_state.page = "Settings"
            st.rerun()
