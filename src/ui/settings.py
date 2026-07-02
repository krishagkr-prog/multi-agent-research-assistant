import streamlit as st
from src.common.config import settings


def render_settings():
    st.markdown("## ⚙️ System Configuration")
    st.markdown(
        "Fine-tune the RAG pipeline parameters, change the active LLM generator model, "
        "and modify database paths."
    )

    with st.form("settings_form"):
        st.markdown("### 🤖 LLM Generator Settings")
        
        gen_type = st.selectbox(
            "Generator Type",
            ["hf", "ollama", "mock"],
            index=["hf", "ollama", "mock"].index(settings.GENERATOR_TYPE)
        )
        
        llm_model = st.text_input(
            "LLM Model Name",
            value=settings.LLM_MODEL_NAME,
            help="HuggingFace model ID or Ollama model name"
        )
        
        ollama_url = st.text_input(
            "Ollama API URL",
            value=settings.OLLAMA_API_URL
        )

        st.markdown("---")
        st.markdown("### 📚 Chunking and Retrieval Parameters")
        
        chunk_size = st.slider(
            "Chunk Size (tokens/characters)",
            min_value=128,
            max_value=2048,
            value=int(settings.CHUNK_SIZE),
            step=64
        )
        
        chunk_overlap = st.slider(
            "Chunk Overlap (tokens/characters)",
            min_value=0,
            max_value=512,
            value=int(settings.CHUNK_OVERLAP),
            step=10
        )

        st.markdown("---")
        st.markdown("### 🛠️ Directory and Database Configurations")
        
        chroma_path = st.text_input(
            "ChromaDB Persistence Path",
            value=settings.CHROMA_DB_PATH
        )
        
        db_path = st.text_input(
            "Metadata SQLite DB Path",
            value=str(settings.DB_PATH)
        )

        # Form Submit
        submitted = st.form_submit_button("Save and Apply Configuration", type="primary")
        if submitted:
            # 1. Update config settings in-memory
            settings.GENERATOR_TYPE = gen_type
            settings.LLM_MODEL_NAME = llm_model
            settings.OLLAMA_API_URL = ollama_url
            settings.CHUNK_SIZE = chunk_size
            settings.CHUNK_OVERLAP = chunk_overlap
            settings.CHROMA_DB_PATH = chroma_path
            
            # 2. Reset the cached pipeline and workflows in session state to force reloading
            if "pipeline" in st.session_state:
                del st.session_state["pipeline"]
            
            st.success("Configuration successfully saved! System pipeline re-initialized with new parameters.")
            st.rerun()
