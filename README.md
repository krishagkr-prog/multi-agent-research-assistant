# 🌌 Multi-Agent Research Assistant

> **An adversarial multi-agent AI system for scientific literature understanding, research planning, and knowledge discovery — powered by LangGraph, ChromaDB, and HuggingFace.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2%2B-orange)](https://github.com/langchain-ai/langgraph)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5%2B-green)](https://www.trychroma.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.58%2B-red)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## ✨ Features

| Capability | Details |
|---|---|
| 🤖 **Multi-Agent Graph** | LangGraph-orchestrated pipeline: Planner → Retriever → Critic → Synthesizer → Verifier |
| 🔍 **Hybrid Retrieval** | Dense vector search (ChromaDB) with optional cross-encoder reranking |
| 📚 **PDF Ingestion** | Full PyMuPDF parsing → semantic chunking → persistent vector storage |
| 🧪 **Groundedness Audit** | Every generated answer is automatically checked for citation validity |
| 📊 **Experiment Telemetry** | All queries logged to JSONL with latency, groundedness scores, and audit status |
| 🖥️ **Streamlit Dashboard** | Full-featured web UI: Dashboard, Workspace, Ingestion, Telemetry, Settings |
| ⌨️ **CLI Interface** | Terminal-based chat with Single-Agent RAG and Multi-Agent LangGraph modes |
| 🔌 **Pluggable Generators** | Supports HuggingFace Serverless API, Ollama (local), or Mock (offline) |
| 🗄️ **SQLite Metadata Registry** | Persistent document metadata tracking separate from the vector store |

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│                  Multi-Agent LangGraph                   │
│                                                          │
│  ┌─────────┐   ┌───────────┐   ┌────────┐               │
│  │ Planner │──▶│ Retriever │──▶│ Critic │               │
│  └─────────┘   └───────────┘   └────────┘               │
│       │               │             │                    │
│       │ sub-questions │ ChromaDB    │ contradictions?    │
│       │               │             ▼                    │
│       │               │      ┌─────────────┐            │
│       └───────────────┴─────▶│ Synthesizer │            │
│                               └─────────────┘            │
│                                      │                   │
│                                      ▼                   │
│                               ┌──────────┐               │
│                               │ Verifier │               │
│                               └──────────┘               │
└─────────────────────────────────────────────────────────┘
    │
    ▼
Groundedness Audit → Telemetry Logging → Answer
```

**Single-Agent mode** (RAG Pipeline):

```
Query → Clean → Embed → ChromaDB Search → Prompt Build → LLM Generate → Audit → Log → Answer
```

---

## 📁 Project Structure

```
agentic-research-assistant/
│
├── src/
│   ├── common/             # Settings (pydantic-settings) & logging
│   │   ├── config.py
│   │   └── logging_utils.py
│   │
│   ├── ingestion/          # PDF parsing, cleaning, chunking
│   │   ├── parser.py       # PyMuPDF-based block extractor
│   │   ├── cleaner.py      # Whitespace & hyphenation repair
│   │   └── chunker.py      # LangChain RecursiveCharacterTextSplitter
│   │
│   ├── embedding/          # Embedding model abstraction
│   │   ├── base.py         # Abstract BaseEmbedder
│   │   ├── local.py        # sentence-transformers (GPU/CPU)
│   │   └── mock.py         # Deterministic mock (no model needed)
│   │
│   ├── vector_store/       # Vector store abstraction
│   │   ├── base.py         # Abstract BaseVectorStore
│   │   └── chroma_store.py # ChromaDB persistent implementation
│   │
│   ├── retrieval/
│   │   └── hybrid_retriever.py  # Dense + optional cross-encoder rerank
│   │
│   ├── generation/         # LLM generation
│   │   ├── prompt_builder.py    # Citiation-enforcing prompt templates
│   │   ├── hf_api.py            # HuggingFace Serverless Inference
│   │   ├── local_api.py         # Ollama local LLM
│   │   └── mock.py              # HF free API with offline fallback
│   │
│   ├── audit/
│   │   └── groundedness.py      # Citation validity checker
│   │
│   ├── evaluation/
│   │   └── telemetry.py         # JSONL experiment logger
│   │
│   ├── metadata/
│   │   └── manager.py           # SQLite document registry
│   │
│   ├── agentic/            # LangGraph multi-agent graph
│   │   ├── state.py             # Pydantic AgentState schema
│   │   ├── graph.py             # Graph builder & conditional routing
│   │   └── agents/
│   │       ├── planner.py       # Query decomposition agent
│   │       ├── retriever_node.py # Retrieval wrapper node
│   │       ├── critic.py        # Contradiction detection agent
│   │       ├── synthesizer.py   # Answer drafting agent
│   │       └── verifier.py      # Citation verification agent
│   │
│   ├── workflows/
│   │   └── literature_review.py # End-to-end review workflow
│   │
│   ├── ui/                 # Streamlit page modules
│   │   ├── home.py              # Dashboard & system status
│   │   ├── workspace.py         # Query execution & report display
│   │   ├── ingestion.py         # PDF upload & document registry
│   │   ├── telemetry.py         # Metrics charts & run log explorer
│   │   └── settings.py          # Live configuration panel
│   │
│   └── pipeline.py         # Single-agent RAG pipeline (orchestrator)
│
├── tests/                  # Unit tests (pytest)
├── data/                   # Runtime data (auto-created)
│   ├── raw/                # Uploaded PDFs
│   ├── parsed/             # Intermediate parsed JSON
│   ├── chroma_db/          # Persistent ChromaDB collections
│   ├── experiments/        # runs.jsonl telemetry logs
│   └── metadata.db         # SQLite document registry
│
├── app.py                  # Streamlit application entry point
├── chat.py                 # CLI chat entry point
├── ingest.py               # CLI bulk PDF ingestor
└── pyproject.toml
```

---

## 🚀 Quickstart

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/agentic-research-assistant.git
cd agentic-research-assistant
```

### 2. Install Dependencies

```bash
pip install -e .
```

> **Requires Python 3.10+**. GPU is optional — the system auto-falls back to CPU embedding and mock generation if models are unavailable.

### 3. Configure Environment (Optional)

The system works out-of-the-box with zero configuration using HuggingFace's free serverless inference API for generation. To override defaults, create a `.env` file in the project root:

```env
# Generator: "hf" (default) | "ollama" | "mock"
MAR_GENERATOR_TYPE=hf

# HuggingFace model ID (for "hf" generator)
MAR_LLM_MODEL_NAME=Qwen/Qwen2.5-72B-Instruct

# Ollama endpoint (for "ollama" generator)
MAR_OLLAMA_API_URL=http://localhost:11434/api/generate

# Embedding model (sentence-transformers compatible)
MAR_EMBEDDING_MODEL=all-MiniLM-L6-v2

# ChromaDB persistence path
MAR_CHROMA_DB_PATH=./data/chroma_db

# Logging level
MAR_LOG_LEVEL=INFO
```

All variables are prefixed with `MAR_` and are read automatically via `pydantic-settings`.

### 4. Run the Streamlit Web App

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### 5. (Alternative) Run the CLI

```bash
# Single-Agent RAG mode
python chat.py --mode rag

# Multi-Agent LangGraph mode
python chat.py --mode agent
```

### 6. Ingest Your Own PDFs (CLI)

Place PDF files in `data/raw/` then run:

```bash
python ingest.py
```

---

## 🧪 Running Tests

```bash
python -m pytest
```

All 15 unit tests should pass. Tests cover: agents, audit, vector store, chunker, cleaner, embedding, generation, and telemetry.

---

## 🔌 Generator Backends

| Mode | Setup | Best For |
|---|---|---|
| `hf` (default) | No setup — uses HuggingFace free serverless API | Quick start, cloud |
| `ollama` | Install [Ollama](https://ollama.com/) + pull a model | Full privacy, local GPU |
| `mock` | None | Testing, offline development |

Switch backends by setting `MAR_GENERATOR_TYPE` in your `.env` file or via the **Settings** page in the web app.

---

## 🤖 Multi-Agent Pipeline — How It Works

1. **Planner** — Decomposes the research query into 2–3 targeted sub-questions using an LLM.
2. **Retriever** — Executes hybrid vector search on ChromaDB for each sub-question, deduplicating results.
3. **Critic** — Reviews retrieved context for contradictions or insufficiency. Returns `PASS` or `FAIL: <reason>`.
4. **Synthesizer** — Drafts a cited answer using only the provided context, guided by the critic's feedback.
5. **Verifier** — Validates that every `[Source ID: X]` in the synthesized answer maps to a known chunk. Flags ungrounded claims.
6. **Loop guard** — Maximum 5 iterations before the graph forces termination to prevent infinite loops.

---

## 📊 Telemetry & Evaluation

Every query run is automatically logged to `data/experiments/runs.jsonl` with:

- `timestamp`, `query`, `latency_ms`
- `groundedness_score` (0.0 – 1.0) and `audit_status` (`PASS`/`FAIL`)
- `retrieved_chunk_ids`, `response_snippet`
- `generator`, `retriever_confidence`, `generator_confidence`

View aggregate metrics and trend charts from the **Telemetry** tab in the web dashboard.

---

## 🗺️ Roadmap

- [ ] Cross-encoder reranker integration (sentence-transformers `CrossEncoder`)
- [ ] ArXiv live ingestion via API
- [ ] Multi-document comparative analysis workflow
- [ ] Export research reports as PDF/Markdown

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Commit your changes (`git commit -m 'feat: add my feature'`)
4. Push to the branch (`git push origin feature/my-feature`)
5. Open a Pull Request

Please ensure all tests pass (`python -m pytest`) before submitting.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">
  <sub>Built with ❤️ using LangGraph · ChromaDB · HuggingFace · Streamlit</sub>
</div>
