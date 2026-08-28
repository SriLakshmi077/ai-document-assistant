# 📚 AI Document & Knowledge Assistant (RAG System)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end, production-grade **Retrieval-Augmented Generation (RAG)** Document & Knowledge Assistant built for the **Innovation Hacks AI Internship 2026 (Week 02 — Medium Difficulty)**.

The system empowers users to upload custom multi-format documents (PDF, DOCX, TXT, MD, CSV, JSON), extract text with metadata, recursively chunk content, generate dense vector embeddings, perform high-speed cosine vector search, and generate grounded answers with **exact source citations** and **hallucination guardrails**.

---

## 🌟 Key Features

- 📄 **Multi-Format Ingestion**: Supports `.pdf`, `.docx`, `.txt`, `.md`, `.csv`, and `.json` with automatic encoding detection and page-level provenance.
- ✂️ **Recursive Text Chunking**: Semantic character splitting with configurable chunk size and sliding-window overlap.
- 🧠 **Embeddings & Vector Search**: High-performance normalized vector indexing (FAISS & vectorized NumPy engine) with metadata filtering.
- 🤖 **Multi-LLM Support**: Built-in support for **Google Gemini** (`gemini-2.5-flash`), **OpenAI** (`gpt-4o-mini`), and an **Offline Local Extractive Synthesizer** (runs 100% without external API keys).
- 📌 **Exact Source Citations**: Every answer displays the source document, page number, relevance score percentage, and raw excerpt snippet.
- 🛡️ **Hallucination Guardrails**: Detects out-of-domain / unsupported questions when confidence is below threshold, preventing fabricated answers.
- ⚡ **Dual Interface**:
  - **FastAPI REST API**: Complete with Swagger UI (`/docs`) and ReDoc (`/redoc`).
  - **Streamlit Web UI**: Interactive dashboard with real-time chat, chunk visualizer, document library manager, and analytics.
- 🧪 **Comprehensive Test Suite**: Pytest test suite covering loader, chunker, vector store, RAG pipeline, and API endpoints.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Ingestion["1. Document Ingestion Pipeline"]
        A[User Uploads: PDF / DOCX / TXT / MD] --> B[Document Loader & Text Extraction]
        B --> C[Recursive Character Splitter]
        C --> D[Embedding Engine: Local / Gemini / OpenAI]
        D --> E[(FAISS / NumPy Vector Store)]
    end

    subgraph QueryPipeline["2. RAG Retrieval & Generation"]
        F[User Question] --> G[Query Embedder]
        G --> H[Cosine Similarity Search & Top-K Retrieval]
        E -.-> H
        H --> I{Similarity Score >= Threshold?}
        I -- Yes --> J[Construct Grounded Prompt with Context Snippets]
        I -- No --> K[Polite Fallback: Context Insufficient]
        J --> L[LLM: Google Gemini / OpenAI / Local]
        L --> M[Grounded Answer + Source Citations]
    end

    subgraph Interfaces["3. Interfaces"]
        M --> N[Streamlit Interactive Web UI]
        M --> O[FastAPI REST Endpoints]
    end
```

---

## 📁 Project Structure

```
ai-document-assistant/
├── rag_backend/
│   ├── __init__.py
│   ├── config.py              # Configuration & environment settings
│   ├── schemas.py             # Pydantic schemas for requests, responses & citations
│   ├── document_loader.py     # Multi-format document parser (PDF, DOCX, TXT, MD, CSV, JSON)
│   ├── text_splitter.py       # Recursive text chunker with overlap
│   ├── embeddings.py          # Embeddings engine (SentenceTransformers / Gemini / OpenAI / Builtin)
│   ├── vector_store.py        # Vector search engine with persistence & filtering
│   ├── rag_engine.py          # RAG pipeline, LLM generation, citations & guardrails
│   ├── main.py                # FastAPI application entrypoint
│   └── api/
│       ├── __init__.py
│       └── routes.py          # REST endpoints (/upload, /query, /chat, /documents, /health)
├── ui/
│   ├── streamlit_app.py       # Interactive Streamlit application
│   └── app.py                 # Streamlit entrypoint forwarder
├── sample_docs/               # Sample knowledge base documents for out-of-the-box demo
│   ├── ai_internship_handbook.txt
│   ├── quantum_computing_guide.md
│   └── renewable_energy_faq.txt
├── tests/
│   ├── test_document_loader.py
│   ├── test_text_splitter.py
│   ├── test_rag_pipeline.py
│   └── test_api.py
├── run.py                     # Unified CLI runner (backend, ui, tests)
├── requirements.txt           # Project dependencies
├── .env.example               # Environment variables template
└── README.md                  # Project documentation
```

---

## 🚀 Quickstart Guide

### 1. Clone & Set Up Environment

```bash
git clone <your-repo-url>
cd ai-document-assistant

# Create and activate virtual environment
python -m venv venv

# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Variables (Optional)

Copy `.env.example` to `.env` and add your API key if you wish to use Google Gemini or OpenAI:

```bash
cp .env.example .env
```

```ini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

> [!NOTE]
> If no API key is provided, the system automatically uses its built-in **Local Grounded Extractive Mode**, allowing full functionality without any external API accounts!

---

## 🖥️ Running the Application

### Option A: Interactive Streamlit Web Interface

```bash
python run.py ui
```
Open **`http://localhost:8501`** in your browser.

**Web UI Features:**
- 📤 Drag-and-drop multiple PDF, DOCX, TXT, MD files.
- 📑 Click **"Load Sample Knowledge Base"** for an instant 1-click demo.
- 💬 Ask in-domain and out-of-domain questions with citation expanders.
- 🔍 Inspect raw retrieved chunks and cosine similarity rankings in the **Vector Search Inspector** tab.
- 📊 View chunk distributions and character metrics in the **Analytics** tab.

---

### Option B: FastAPI REST Backend

```bash
python run.py backend
```
- API Server: `http://127.0.0.1:8000`
- Interactive Swagger Docs: **`http://127.0.0.1:8000/docs`**
- ReDoc Documentation: `http://127.0.0.1:8000/redoc`

---

## 🔌 API Reference & Usage Examples

### 1. System Health Check
```bash
curl -X GET "http://127.0.0.1:8000/api/health"
```
**Response:**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "total_documents_indexed": 3,
  "total_vectors": 18,
  "embedding_provider": "local",
  "llm_provider": "gemini",
  "gemini_configured": true,
  "openai_configured": false
}
```

---

### 2. Upload and Index Documents
```bash
curl -X POST "http://127.0.0.1:8000/api/upload" \
     -F "files=@sample_docs/ai_internship_handbook.txt" \
     -F "chunk_size=500" \
     -F "chunk_overlap=100"
```

---

### 3. Query the Knowledge Base
```bash
curl -X POST "http://127.0.0.1:8000/api/query" \
     -H "Content-Type: application/json" \
     -d '{
       "query": "What are the core requirements of Week 02?",
       "top_k": 3,
       "similarity_threshold": 0.30
     }'
```
**Sample Response:**
```json
{
  "query": "What are the core requirements of Week 02?",
  "answer": "The core requirements for Week 02 include Document Upload & Ingestion (PDF, DOCX, TXT, MD), Text Extraction with metadata, Recursive Character Chunking, Dense Vector Embeddings, Vector Search with FAISS/Chroma, Grounded LLM Generation, Source Citations, Hallucination Guardrails for unsupported questions, and a clean REST API and UI.",
  "citations": [
    {
      "source": ".../ai_internship_handbook.txt",
      "filename": "ai_internship_handbook.txt",
      "page_number": 1,
      "chunk_index": 1,
      "snippet": "2. CORE REQUIREMENTS\nAll interns must fulfill the following technical requirements for Week 02:\n- Document Upload & Ingestion...",
      "similarity_score": 0.892
    }
  ],
  "confidence_score": 0.841,
  "is_supported": true,
  "retrieved_chunks_count": 3,
  "execution_time_ms": 342.5,
  "llm_provider": "gemini"
}
```

---

### 4. Out-of-Domain Guardrail Example
```bash
curl -X POST "http://127.0.0.1:8000/api/query" \
     -H "Content-Type: application/json" \
     -d '{"query": "What is the recipe for chocolate chip cookies?"}'
```
**Sample Response:**
```json
{
  "query": "What is the recipe for chocolate chip cookies?",
  "answer": "I do not have enough information in the uploaded documents to answer your question about 'What is the recipe for chocolate chip cookies?'. Please make sure relevant documents are uploaded and indexed.",
  "citations": [],
  "confidence_score": 0.08,
  "is_supported": false,
  "retrieved_chunks_count": 0,
  "execution_time_ms": 12.1,
  "llm_provider": "mock"
}
```

---

## 🧪 Running Automated Tests

Run the complete test suite with verbose output:

```bash
python run.py test
```

or directly with pytest:

```bash
pytest tests/ -v
```

The test suite validates:
- [x] Multi-format document loading (`.pdf`, `.docx`, `.txt`, `.md`, `.csv`, `.json`)
- [x] Empty and corrupted file error handling
- [x] Recursive character chunking & overlap logic
- [x] Vector embedding generation and cosine similarity search
- [x] Grounded RAG query synthesis & source citation mapping
- [x] Out-of-domain detection & hallucination prevention
- [x] FastAPI endpoints (`/api/health`, `/api/upload`, `/api/query`, `/api/documents`, `/api/reset`)

---

## 🛡️ Security & Best Practices

- **Zero Hardcoded Secrets**: Secrets are loaded securely through environment variables and `.env`.
- **Safe Fallbacks**: If external APIs fail or are rate-limited, the system falls back gracefully.
- **Input Validation**: Rigorous Pydantic schema validation on all inputs and file types.
- **Sanitized Uploads**: Uploaded files are securely stored with filename validation to prevent path traversal.

---

## 📜 License

This project is licensed under the MIT License — see the LICENSE file for details.
Developed for **Innovation Hacks AI Internship 2026**.
