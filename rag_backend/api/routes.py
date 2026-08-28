"""
FastAPI Router defining all RAG endpoints: upload, query, chat, documents, and system health.
"""

import os
import shutil
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Query, status

from rag_backend.config import settings
from rag_backend.schemas import (
    QueryRequest,
    QueryResponse,
    ChatRequest,
    UploadResponse,
    HealthResponse,
    DeleteResponse,
    ResetResponse,
    DocumentInfo
)
from rag_backend.document_loader import DocumentLoader, DocumentLoaderError
from rag_backend.text_splitter import RecursiveCharacterTextSplitter
from rag_backend.embeddings import EmbeddingEngine
from rag_backend.vector_store import VectorStore
from rag_backend.rag_engine import RAGEngine

router = APIRouter()

# Shared singleton instances
vector_store = VectorStore()
embedding_engine = EmbeddingEngine()
rag_engine = RAGEngine(vector_store=vector_store, embedding_engine=embedding_engine)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.CHUNK_SIZE,
    chunk_overlap=settings.CHUNK_OVERLAP
)


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Get system status, index statistics, and LLM configuration."""
    stats = vector_store.get_stats()
    return HealthResponse(
        status="healthy",
        version=settings.VERSION,
        total_documents_indexed=stats["total_documents"],
        total_vectors=stats["total_chunks"],
        embedding_provider=embedding_engine.provider,
        llm_provider=settings.LLM_PROVIDER,
        gemini_configured=bool(settings.GEMINI_API_KEY),
        openai_configured=bool(settings.OPENAI_API_KEY)
    )


@router.post("/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_documents(
    files: List[UploadFile] = File(...),
    chunk_size: Optional[int] = Form(None),
    chunk_overlap: Optional[int] = Form(None)
):
    """
    Upload one or multiple documents (PDF, DOCX, TXT, MD, CSV, JSON).
    Extracts text, splits into chunks, computes embeddings, and indexes into vector store.
    """
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files provided for upload."
        )

    splitter = text_splitter
    if chunk_size or chunk_overlap:
        c_size = chunk_size or settings.CHUNK_SIZE
        c_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        if c_overlap >= c_size:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"chunk_overlap ({c_overlap}) must be less than chunk_size ({c_size})"
            )
        splitter = RecursiveCharacterTextSplitter(chunk_size=c_size, chunk_overlap=c_overlap)

    uploaded_names = []
    total_new_chunks = 0

    for file in files:
        filename = Path(file.filename).name
        if not DocumentLoader.is_supported(filename):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file format for '{filename}'. Allowed: {list(DocumentLoader.SUPPORTED_EXTENSIONS)}"
            )

        saved_path = settings.UPLOAD_DIR / filename
        try:
            with open(saved_path, "wb") as f:
                shutil.copyfileobj(file.file, f)

            raw_docs = DocumentLoader.load(saved_path)
            chunks = splitter.split_documents(raw_docs)
            if not chunks:
                continue

            texts = [c.text for c in chunks]
            vectors = embedding_engine.embed_documents(texts)

            vector_store.delete_document(filename)
            vector_store.add_documents(chunks, vectors)

            uploaded_names.append(filename)
            total_new_chunks += len(chunks)

        except DocumentLoaderError as de:
            if saved_path.exists():
                saved_path.unlink()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Document parsing error on '{filename}': {str(de)}"
            )
        except Exception as e:
            if saved_path.exists():
                saved_path.unlink()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error indexing '{filename}': {str(e)}"
            )
        finally:
            file.file.close()

    stats = vector_store.get_stats()
    return UploadResponse(
        message=f"Successfully indexed {len(uploaded_names)} document(s) into {total_new_chunks} vector chunks.",
        uploaded_files=uploaded_names,
        total_documents=stats["total_documents"],
        total_chunks_created=total_new_chunks,
        total_vectors_in_store=stats["total_chunks"]
    )


@router.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query_knowledge_base(request: QueryRequest):
    """
    Query the document knowledge base using semantic search and grounded LLM generation.
    Returns response with detailed citations and confidence score.
    """
    if not request.query.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query string cannot be empty."
        )

    try:
        response = rag_engine.query(request)
        return response
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error executing RAG query: {str(e)}"
        )


@router.post("/chat", response_model=QueryResponse, tags=["RAG"])
async def chat_knowledge_base(request: ChatRequest):
    """
    Multi-turn conversational RAG endpoint with conversation history awareness.
    """
    if not request.messages:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Chat history cannot be empty."
        )

    try:
        response = rag_engine.chat(request)
        return response
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing chat: {str(e)}"
        )


@router.get("/documents", response_model=List[DocumentInfo], tags=["Documents"])
async def list_documents():
    """List all currently indexed documents with chunk and character counts."""
    return vector_store.get_document_info_list()


@router.delete("/documents/{filename}", response_model=DeleteResponse, tags=["Documents"])
async def delete_document(filename: str):
    """Remove a document and all its chunks from the knowledge base."""
    deleted_chunks = vector_store.delete_document(filename)
    
    upload_file = settings.UPLOAD_DIR / filename
    if upload_file.exists():
        upload_file.unlink()

    stats = vector_store.get_stats()
    return DeleteResponse(
        message=f"Removed '{filename}' ({deleted_chunks} chunks deleted).",
        filename=filename,
        remaining_documents=stats["total_documents"],
        remaining_vectors=stats["total_chunks"]
    )


@router.post("/reset", response_model=ResetResponse, tags=["System"])
async def reset_knowledge_base():
    """Clear all documents and vector embeddings from the knowledge base."""
    vector_store.clear()
    
    for f in settings.UPLOAD_DIR.glob("*"):
        if f.is_file():
            f.unlink()

    return ResetResponse(
        message="Knowledge base successfully reset. All documents and vectors removed.",
        status="cleared"
    )
