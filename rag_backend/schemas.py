"""
Pydantic schemas and data transfer objects for the RAG system.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime, timezone


class DocumentMetadata(BaseModel):
    """Metadata attached to each chunk of a document."""
    source: str = Field(..., description="Original file path or unique identifier")
    filename: str = Field(..., description="Name of the document file")
    file_type: str = Field(..., description="Extension or format (pdf, docx, txt, md)")
    page_number: Optional[int] = Field(default=None, description="Page number for paged documents like PDF")
    chunk_index: int = Field(default=0, description="Sequential index of the chunk within the document")
    total_chunks: int = Field(default=1, description="Total chunks extracted from the document")
    char_count: int = Field(default=0, description="Character count in this chunk")
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class DocumentChunk(BaseModel):
    """Represents a text chunk ready for vector embedding and retrieval."""
    id: str = Field(..., description="Unique chunk ID, e.g., filename_chunk_0")
    text: str = Field(..., description="The textual chunk content")
    metadata: DocumentMetadata = Field(..., description="Associated document metadata")


class DocumentInfo(BaseModel):
    """Summary information of an indexed document."""
    filename: str
    file_type: str
    file_size_bytes: int
    total_chunks: int
    total_characters: int
    indexed_at: str


class Citation(BaseModel):
    """A precise reference to source context used by the LLM."""
    source: str
    filename: str
    page_number: Optional[int] = None
    chunk_index: int
    snippet: str
    similarity_score: float = Field(..., description="Cosine similarity score (0.0 to 1.0)")


class QueryRequest(BaseModel):
    """Request payload for answering a single user query."""
    query: str = Field(..., min_length=1, description="User question or prompt")
    top_k: Optional[int] = Field(default=None, ge=1, le=20, description="Number of context chunks to retrieve")
    similarity_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Minimum similarity score")
    filter_sources: Optional[List[str]] = Field(default=None, description="Optional list of filenames to restrict search to")
    llm_provider: Optional[str] = Field(default=None, description="Override LLM provider (gemini, openai, mock)")


class QueryResponse(BaseModel):
    """Grounded RAG response with citations and diagnostic metrics."""
    query: str
    answer: str
    citations: List[Citation] = Field(default_factory=list)
    confidence_score: float = Field(..., description="Average similarity of top retrieved chunks")
    is_supported: bool = Field(..., description="True if knowledge base contains sufficient context, False if fallback triggered")
    retrieved_chunks_count: int
    execution_time_ms: float
    llm_provider: str


class ChatMessage(BaseModel):
    """A single turn in conversational history."""
    role: str = Field(..., description="'user', 'assistant', or 'system'")
    content: str = Field(...)


class ChatRequest(BaseModel):
    """Conversational RAG request with multi-turn message history."""
    messages: List[ChatMessage] = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    similarity_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    filter_sources: Optional[List[str]] = Field(default=None)


class UploadResponse(BaseModel):
    """Response returned after processing and indexing document uploads."""
    message: str
    uploaded_files: List[str]
    total_documents: int
    total_chunks_created: int
    total_vectors_in_store: int


class HealthResponse(BaseModel):
    """System health and diagnostic status."""
    status: str
    version: str
    total_documents_indexed: int
    total_vectors: int
    embedding_provider: str
    llm_provider: str
    gemini_configured: bool
    openai_configured: bool


class DeleteResponse(BaseModel):
    """Response after deleting a document."""
    message: str
    filename: str
    remaining_documents: int
    remaining_vectors: int


class ResetResponse(BaseModel):
    """Response after clearing the entire knowledge base."""
    message: str
    status: str
