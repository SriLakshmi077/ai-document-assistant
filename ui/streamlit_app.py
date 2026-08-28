"""
Streamlit Web Interface for the AI Document / Knowledge Assistant (RAG System).
Provides document management, interactive chat, citation inspector, and RAG diagnostics.
"""

import os
import sys
import time
from pathlib import Path

# Add project root directory to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from rag_backend.config import settings
from rag_backend.schemas import QueryRequest, ChatRequest, ChatMessage
from rag_backend.document_loader import DocumentLoader
from rag_backend.text_splitter import RecursiveCharacterTextSplitter
from rag_backend.embeddings import EmbeddingEngine
from rag_backend.vector_store import VectorStore
from rag_backend.rag_engine import RAGEngine

# Page Configuration
st.set_page_config(
    page_title="AI Document & Knowledge Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for polished, modern look
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .citation-card {
        background-color: #F8FAFC;
        border-left: 4px solid #3B82F6;
        padding: 10px 14px;
        margin-bottom: 10px;
        border-radius: 4px;
        font-size: 0.9rem;
    }
    .badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 5px;
    }
    .badge-blue { background-color: #DBEAFE; color: #1E40AF; }
    .badge-green { background-color: #DCFCE7; color: #166534; }
    .badge-orange { background-color: #FFEDD5; color: #9A3412; }
    .metric-container {
        background-color: #F1F5F9;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_rag_components():
    """Initialize singleton RAG components."""
    vs = VectorStore()
    emb = EmbeddingEngine()
    rag = RAGEngine(vector_store=vs, embedding_engine=emb)
    return vs, emb, rag


vector_store, embedding_engine, rag_engine = get_rag_components()


# Initialize Session States
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "sample_loaded" not in st.session_state:
    st.session_state.sample_loaded = False


# ==========================================
# SIDEBAR: Configuration & Document Manager
# ==========================================
with st.sidebar:
    st.image("https://img.icons8.com/isometric/100/brain.png", width=64)
    st.title("Knowledge Base")
    
    # 1. LLM Provider Setup
    st.subheader("⚙️ Model Configuration")
    llm_provider = st.selectbox(
        "LLM Provider",
        options=["Gemini (Recommended)", "OpenAI", "Local Grounded Extractor (Offline)"],
        index=0 if settings.GEMINI_API_KEY else (1 if settings.OPENAI_API_KEY else 2)
    )

    provider_code = "gemini" if "Gemini" in llm_provider else ("openai" if "OpenAI" in llm_provider else "mock")

    if provider_code == "gemini":
        gemini_key = st.text_input(
            "Gemini API Key",
            value=settings.GEMINI_API_KEY or "",
            type="password",
            help="Get your key at https://aistudio.google.com/"
        )
        if gemini_key:
            settings.GEMINI_API_KEY = gemini_key
            settings.LLM_PROVIDER = "gemini"
    elif provider_code == "openai":
        openai_key = st.text_input(
            "OpenAI API Key",
            value=settings.OPENAI_API_KEY or "",
            type="password",
            help="Get your key at https://platform.openai.com/"
        )
        if openai_key:
            settings.OPENAI_API_KEY = openai_key
            settings.LLM_PROVIDER = "openai"
    else:
        st.info("💡 Running in local zero-API mode. Answers are synthesized directly from retrieved document sentences.")
        settings.LLM_PROVIDER = "mock"

    st.markdown("---")

    # 2. Document Ingestion
    st.subheader("📁 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT, MD, CSV, JSON",
        type=["pdf", "docx", "txt", "md", "csv", "json"],
        accept_multiple_files=True
    )

    with st.expander("🔧 Advanced Chunking Settings"):
        chunk_size = st.slider("Chunk Size (characters)", min_value=200, max_value=1500, value=settings.CHUNK_SIZE, step=50)
        chunk_overlap = st.slider("Chunk Overlap (characters)", min_value=20, max_value=300, value=settings.CHUNK_OVERLAP, step=10)
        top_k = st.slider("Top-K Retrieved Chunks", min_value=1, max_value=8, value=settings.TOP_K, step=1)
        sim_threshold = st.slider("Similarity Threshold", min_value=0.0, max_value=0.8, value=settings.SIMILARITY_THRESHOLD, step=0.05)

    if uploaded_files and st.button("📥 Process & Index Uploads", use_container_width=True, type="primary"):
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        total_chunks = 0
        
        with st.spinner("Parsing, chunking, and embedding documents..."):
            for f in uploaded_files:
                save_path = settings.UPLOAD_DIR / f.name
                with open(save_path, "wb") as out:
                    out.write(f.getbuffer())

                try:
                    raw_docs = DocumentLoader.load(save_path)
                    chunks = splitter.split_documents(raw_docs)
                    if chunks:
                        texts = [c.text for c in chunks]
                        vectors = embedding_engine.embed_documents(texts)
                        vector_store.delete_document(f.name)
                        vector_store.add_documents(chunks, vectors)
                        total_chunks += len(chunks)
                except Exception as e:
                    st.error(f"Error processing {f.name}: {str(e)}")

        st.success(f"Indexed {len(uploaded_files)} file(s) into {total_chunks} chunks!")
        time.sleep(0.5)
        st.rerun()

    # Load Sample Documents Button
    if st.button("📑 Load Sample Knowledge Base", use_container_width=True):
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        sample_files = list(settings.SAMPLE_DOCS_DIR.glob("*.*"))
        loaded_count = 0
        
        with st.spinner("Indexing sample documents..."):
            for sample_file in sample_files:
                if DocumentLoader.is_supported(sample_file.name):
                    try:
                        raw_docs = DocumentLoader.load(sample_file)
                        chunks = splitter.split_documents(raw_docs)
                        if chunks:
                            texts = [c.text for c in chunks]
                            vectors = embedding_engine.embed_documents(texts)
                            vector_store.delete_document(sample_file.name)
                            vector_store.add_documents(chunks, vectors)
                            loaded_count += 1
                    except Exception as e:
                        pass
        
        st.session_state.sample_loaded = True
        st.success(f"Loaded {loaded_count} sample documents!")
        time.sleep(0.5)
        st.rerun()

    st.markdown("---")

    # 3. Document Library List
    doc_list = vector_store.get_document_info_list()
    st.subheader(f"📚 Document Library ({len(doc_list)})")
    
    if doc_list:
        for doc in doc_list:
            col_info, col_del = st.columns([4, 1])
            with col_info:
                st.markdown(f"**{doc.filename}**")
                st.caption(f"{doc.file_type.upper()} • {doc.total_chunks} chunks • {doc.total_characters:,} chars")
            with col_del:
                if st.button("🗑️", key=f"del_{doc.filename}", help=f"Delete {doc.filename}"):
                    vector_store.delete_document(doc.filename)
                    st.rerun()
    else:
        st.caption("No documents indexed yet. Upload files or load sample documents above.")

    # Reset Button
    if doc_list:
        if st.button("⚠️ Clear Knowledge Base", use_container_width=True):
            vector_store.clear()
            st.session_state.chat_history = []
            st.rerun()


# ==========================================
# MAIN INTERFACE TABS
# ==========================================
st.markdown('<div class="main-header">📚 AI Document & Knowledge Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Retrieval-Augmented Generation (RAG) system with precision citations and hallucination guardrails.</div>', unsafe_allow_html=True)

tab_chat, tab_search, tab_analytics, tab_docs = st.tabs([
    "💬 Chat Assistant",
    "🔍 Vector Search Inspector",
    "📊 Knowledge Base Analytics",
    "📖 API & Architecture"
])

# ------------------------------------------
# TAB 1: Chat Assistant
# ------------------------------------------
with tab_chat:
    stats = vector_store.get_stats()
    
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Indexed Documents", stats["total_documents"])
    with m2:
        st.metric("Vector Chunks", stats["total_chunks"])
    with m3:
        st.metric("Active LLM", settings.LLM_PROVIDER.capitalize())
    with m4:
        st.metric("Embedding Model", embedding_engine.provider)

    if stats["total_chunks"] == 0:
        st.warning("⚠️ Your knowledge base is currently empty. Upload documents in the sidebar or click **'Load Sample Knowledge Base'** to start asking questions!")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "citations" in msg and msg["citations"]:
                with st.expander(f"📌 View {len(msg['citations'])} Source Citations & References", expanded=False):
                    for idx, cit in enumerate(msg["citations"], 1):
                        pg_str = f" • Page {cit['page_number']}" if cit.get("page_number") else ""
                        score_pct = cit['similarity_score'] * 100
                        st.markdown(f"""
                        <div class="citation-card">
                            <span class="badge badge-blue">#{idx}</span>
                            <span class="badge badge-green">{cit['filename']}{pg_str}</span>
                            <span class="badge badge-orange">Relevance: {score_pct:.1f}%</span>
                            <p style="margin-top: 6px; color: #334155;"><em>"{cit['snippet']}"</em></p>
                        </div>
                        """, unsafe_allow_html=True)

    prompt = st.chat_input("Ask a question about your uploaded documents...")
    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving knowledge base context & synthesizing answer..."):
                query_req = QueryRequest(
                    query=prompt,
                    top_k=top_k,
                    similarity_threshold=sim_threshold,
                    llm_provider=provider_code
                )
                response = rag_engine.query(query_req)

                st.markdown(response.answer)

                if response.citations:
                    with st.expander(f"📌 View {len(response.citations)} Source Citations & References", expanded=False):
                        for idx, cit in enumerate(response.citations, 1):
                            pg_str = f" • Page {cit.page_number}" if cit.page_number else ""
                            score_pct = cit.similarity_score * 100
                            st.markdown(f"""
                            <div class="citation-card">
                                <span class="badge badge-blue">#{idx}</span>
                                <span class="badge badge-green">{cit.filename}{pg_str}</span>
                                <span class="badge badge-orange">Relevance: {score_pct:.1f}%</span>
                                <p style="margin-top: 6px; color: #334155;"><em>"{cit.snippet}"</em></p>
                            </div>
                            """, unsafe_allow_html=True)

                status_icon = "✅ Grounded" if response.is_supported else "⚠️ Out-of-Domain"
                st.caption(f"{status_icon} • Confidence: {response.confidence_score:.1%} • Chunks: {response.retrieved_chunks_count} • Latency: {response.execution_time_ms:.1f}ms • Provider: {response.llm_provider}")

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": response.answer,
                    "citations": [c.model_dump() for c in response.citations]
                })

# ------------------------------------------
# TAB 2: Vector Search Inspector
# ------------------------------------------
with tab_search:
    st.subheader("🔍 Real-Time Semantic Vector Search")
    st.write("Inspect how the vector store retrieves, ranks, and scores chunks for any search phrase.")

    search_query = st.text_input("Enter a test query to inspect raw similarity matching:", value="What is the objective of the AI internship?")
    search_k = st.slider("Inspect Top-K Results", 1, 10, 5, key="search_k_slider")

    if search_query:
        q_vec = embedding_engine.embed_query(search_query)
        results = vector_store.similarity_search(query_vector=q_vec, top_k=search_k, threshold=0.0)

        if results:
            st.success(f"Found {len(results)} matching chunks in index:")
            for rank, (chunk, score) in enumerate(results, 1):
                meta = chunk.metadata
                with st.expander(f"Rank #{rank} | {meta.filename} (Page {meta.page_number or 1}) — Cosine Similarity: {score:.3f} ({score*100:.1f}%)"):
                    st.code(chunk.text, language="markdown")
                    st.json({
                        "chunk_id": chunk.id,
                        "filename": meta.filename,
                        "file_type": meta.file_type,
                        "page_number": meta.page_number,
                        "chunk_index": meta.chunk_index,
                        "char_count": meta.char_count,
                        "similarity_score": round(score, 4)
                    })
        else:
            st.info("No chunks found in vector index.")

# ------------------------------------------
# TAB 3: Knowledge Base Analytics
# ------------------------------------------
with tab_analytics:
    st.subheader("📊 Document & Vector Index Analytics")
    doc_info_list = vector_store.get_document_info_list()
    
    if doc_info_list:
        import pandas as pd
        df = pd.DataFrame([d.model_dump() for d in doc_info_list])
        st.dataframe(df, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.write("#### Chunks per Document")
            st.bar_chart(df.set_index("filename")["total_chunks"])
        with col_b:
            st.write("#### Character Volume")
            st.bar_chart(df.set_index("filename")["total_characters"])
    else:
        st.info("No documents to analyze yet.")

# ------------------------------------------
# TAB 4: API & Architecture
# ------------------------------------------
with tab_docs:
    st.subheader("🏗️ System Architecture & RAG Pipeline")
    st.markdown("""
    ```mermaid
    flowchart LR
        Doc[PDF / DOCX / TXT / MD] --> Loader[Document Loader]
        Loader --> Chunker[Recursive Text Splitter]
        Chunker --> Embedder[Embedding Engine]
        Embedder --> Store[(FAISS / NumPy Vector Store)]
        
        Query[User Question] --> QEmb[Query Embedder]
        QEmb --> Store
        Store --> TopK[Top-K Ranked Chunks]
        TopK --> Guard[Confidence & Grounding Guardrails]
        Guard --> LLM[Google Gemini / OpenAI / Local]
        LLM --> Out[Answer + Verified Citations]
    ```
    """)
    st.markdown("---")
    st.subheader("🔌 FastAPI REST API Integration")
    st.markdown("""
    The system comes with a full **FastAPI REST API**. You can execute queries or upload files programmatically:
    
    **1. Query Endpoint:**
    ```bash
    curl -X POST "http://127.0.0.1:8000/api/query" \\
         -H "Content-Type: application/json" \\
         -d '{"query": "What are the core requirements of Week 02?", "top_k": 4}'
    ```

    **2. Upload Endpoint:**
    ```bash
    curl -X POST "http://127.0.0.1:8000/api/upload" \\
         -F "files=@my_document.pdf"
    ```

    **3. Swagger Interactive Docs:** Available at `http://127.0.0.1:8000/docs`
    """)
