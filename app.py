import streamlit as st
from src.pipeline import RAGPipeline
from src.common.config import settings
from src.ui.home import render_home
from src.ui.workspace import render_workspace
from src.ui.ingestion import render_ingestion
from src.ui.telemetry import render_telemetry
from src.ui.settings import render_settings


# 1. Page Configuration
st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Pipeline Initialization & Session State Management
if "pipeline" not in st.session_state:
    with st.spinner("Initializing system embeddings, vector store, and generator engine..."):
        st.session_state["pipeline"] = RAGPipeline()

if "page" not in st.session_state:
    st.session_state["page"] = "Dashboard"

pipeline = st.session_state["pipeline"]

# 3. Sidebar Navigation Panel
st.sidebar.markdown("# 🌌 MAR Assistant")
st.sidebar.markdown("---")

# Navigation choice
page_choice = st.sidebar.radio(
    "Navigation System",
    ["Dashboard", "Workspace", "Ingestion", "Telemetry", "Settings"],
    index=["Dashboard", "Workspace", "Ingestion", "Telemetry", "Settings"].index(st.session_state.page)
)
st.session_state.page = page_choice

st.sidebar.markdown("---")

# Quick connection display in sidebar
st.sidebar.markdown("### 🖥️ Status Panel")
st.sidebar.markdown("- **System Core:** `ONLINE`")
try:
    vector_count = pipeline.vector_store.collection.count()
    st.sidebar.markdown(f"- **Chroma Collection:** `ONLINE` ({vector_count} chunks)")
except Exception:
    st.sidebar.markdown("- **Chroma Collection:** `OFFLINE`")

st.sidebar.markdown("- **Semantic Retriever:** `ONLINE`")
gen_model_name = getattr(pipeline.generator, "model_name", settings.GENERATOR_TYPE)
st.sidebar.markdown(f"- **Generator Model:** `{gen_model_name.split('/')[-1]}`")

st.sidebar.markdown("---")
st.sidebar.caption("Google DeepMind Advanced Agentic Coding - Antigravity Agent")


# 4. Render Active Page View
if st.session_state.page == "Dashboard":
    render_home(pipeline)
elif st.session_state.page == "Workspace":
    render_workspace(pipeline)
elif st.session_state.page == "Ingestion":
    render_ingestion(pipeline)
elif st.session_state.page == "Telemetry":
    render_telemetry()
elif st.session_state.page == "Settings":
    render_settings()
