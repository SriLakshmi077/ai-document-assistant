"""
RAG Engine: coordinates query embedding, semantic context retrieval,
grounding prompt construction, LLM generation, hallucination guardrails, and citation tracking.
"""

import time
import re
import numpy as np
from typing import List, Optional, Tuple, Dict, Any
from rag_backend.config import settings
from rag_backend.schemas import (
    QueryRequest,
    QueryResponse,
    Citation,
    DocumentChunk,
    ChatMessage,
    ChatRequest
)
from rag_backend.embeddings import EmbeddingEngine
from rag_backend.vector_store import VectorStore


class RAGEngine:
    """
    Core Retrieval-Augmented Generation Engine.
    Handles semantic search, prompt generation, LLM generation, guardrails, and citation mapping.
    """

    SYSTEM_PROMPT = """You are an expert AI Document and Knowledge Assistant.
Your task is to answer the user's question accurately, concisely, and strictly based on the provided context snippets from uploaded documents.

Rules:
1. Rely ONLY on the facts explicitly mentioned in the context below. Do NOT assume, extrapolate, or bring in outside knowledge.
2. If the context does not contain enough information to answer the question completely or accurately, you MUST state:
   "I do not have enough information in the uploaded documents to answer this question." and briefly mention what specific information is missing.
3. When referencing information, cite the source document name and page number if available (e.g. [Document: filename.pdf, Page: 1]).
4. Maintain a professional, helpful, and concise tone.
"""

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        embedding_engine: Optional[EmbeddingEngine] = None
    ):
        self.vector_store = vector_store or VectorStore()
        self.embedding_engine = embedding_engine or EmbeddingEngine()

    def query(self, request: QueryRequest) -> QueryResponse:
        """
        Execute full RAG pipeline for a single question:
        1. Embed question
        2. Retrieve top-k semantic chunks with similarity scoring
        3. Check confidence and guardrails (detect unsupported/out-of-domain questions)
        4. Synthesize answer with LLM or fallback extractor
        5. Return grounded response with source citations
        """
        start_time = time.time()
        top_k = request.top_k or settings.TOP_K
        threshold = request.similarity_threshold if request.similarity_threshold is not None else settings.SIMILARITY_THRESHOLD

        query_vector = self.embedding_engine.embed_query(request.query)

        retrieved = self.vector_store.similarity_search(
            query_vector=query_vector,
            top_k=top_k,
            threshold=threshold,
            filter_sources=request.filter_sources
        )

        citations: List[Citation] = []
        for chunk, score in retrieved:
            meta = chunk.metadata
            snippet = chunk.text[:200] + ("..." if len(chunk.text) > 200 else "")
            citations.append(
                Citation(
                    source=meta.source,
                    filename=meta.filename,
                    page_number=meta.page_number,
                    chunk_index=meta.chunk_index,
                    snippet=snippet,
                    similarity_score=round(score, 4)
                )
            )

        if retrieved:
            confidence = float(np.mean([score for _, score in retrieved]))
        else:
            confidence = 0.0

        if not retrieved or confidence < threshold:
            exec_time = (time.time() - start_time) * 1000
            return QueryResponse(
                query=request.query,
                answer=(
                    f"I do not have enough information in the uploaded documents to answer your question "
                    f"about '{request.query}'. Please make sure relevant documents are uploaded and indexed."
                ),
                citations=[],
                confidence_score=round(confidence, 4),
                is_supported=False,
                retrieved_chunks_count=0,
                execution_time_ms=round(exec_time, 2),
                llm_provider=request.llm_provider or settings.LLM_PROVIDER
            )

        provider = (request.llm_provider or settings.LLM_PROVIDER).lower()
        context_str = self._format_context(retrieved)
        answer, active_provider = self._generate_answer(request.query, context_str, provider)
        exec_time = (time.time() - start_time) * 1000

        return QueryResponse(
            query=request.query,
            answer=answer,
            citations=citations,
            confidence_score=round(confidence, 4),
            is_supported=True,
            retrieved_chunks_count=len(retrieved),
            execution_time_ms=round(exec_time, 2),
            llm_provider=active_provider
        )

    def chat(self, request: ChatRequest) -> QueryResponse:
        """Execute conversational RAG over multi-turn chat messages."""
        if not request.messages:
            raise ValueError("Chat messages cannot be empty.")

        latest_message = request.messages[-1].content
        query_req = QueryRequest(
            query=latest_message,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
            filter_sources=request.filter_sources
        )
        return self.query(query_req)

    def _format_context(self, retrieved: List[Tuple[DocumentChunk, float]]) -> str:
        """Format retrieved chunks into clean numbered context blocks with metadata."""
        context_blocks = []
        for idx, (chunk, score) in enumerate(retrieved, 1):
            meta = chunk.metadata
            page_info = f", Page {meta.page_number}" if meta.page_number else ""
            header = f"[Context #{idx} | Source: {meta.filename}{page_info} | Relevance: {score:.1%}]"
            context_blocks.append(f"{header}\n{chunk.text}\n")
        return "\n".join(context_blocks)

    def _generate_answer(self, query: str, context: str, preferred_provider: str) -> Tuple[str, str]:
        """Dispatch generation to Gemini, OpenAI, or Extractive Synthesizer."""
        prompt = (
            f"{self.SYSTEM_PROMPT}\n\n"
            f"--- CONTEXT SNIPPETS ---\n{context}\n"
            f"--- USER QUESTION ---\n{query}\n\n"
            f"Answer:"
        )

        if (preferred_provider == "gemini" or not preferred_provider) and settings.GEMINI_API_KEY:
            try:
                from google import genai
                client = genai.Client(api_key=settings.GEMINI_API_KEY)
                response = client.models.generate_content(
                    model=settings.GEMINI_MODEL,
                    contents=prompt
                )
                if response.text:
                    return response.text.strip(), "gemini"
            except Exception as e:
                pass

        if (preferred_provider == "openai" or not preferred_provider) and settings.OPENAI_API_KEY:
            try:
                from openai import OpenAI
                client = OpenAI(api_key=settings.OPENAI_API_KEY)
                response = client.chat.completions.create(
                    model=settings.OPENAI_MODEL,
                    messages=[
                        {"role": "system", "content": self.SYSTEM_PROMPT},
                        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
                    ],
                    temperature=0.2
                )
                ans = response.choices[0].message.content
                if ans:
                    return ans.strip(), "openai"
            except Exception as e:
                pass

        ans = self._extractive_synthesizer(query, context)
        return ans, "local-extractive"

    def _extractive_synthesizer(self, query: str, context: str) -> str:
        """
        Synthesizes an accurate, grounded answer from the context chunks
        without requiring external LLM API calls.
        """
        query_words = set(w.lower() for w in re.findall(r'\w+', query) if len(w) > 2)
        paragraphs = [p.strip() for p in context.split("\n\n") if p.strip() and not p.startswith("[Context #")]
        
        scored_sentences = []
        for p in paragraphs:
            sentences = re.split(r'(?<=[.?!])\s+', p)
            for s in sentences:
                s_clean = s.strip()
                if len(s_clean) < 15:
                    continue
                s_words = set(w.lower() for w in re.findall(r'\w+', s_clean))
                overlap = len(query_words.intersection(s_words))
                if overlap > 0:
                    scored_sentences.append((overlap, s_clean))

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        top_sentences = [s for _, s in scored_sentences[:3]]

        if top_sentences:
            synthesis = " ".join(top_sentences)
            return (
                f"Based on the provided documents:\n\n"
                f"{synthesis}\n\n"
                f"*(Answer generated via local grounded retrieval engine)*"
            )
        else:
            return (
                f"Based on the retrieved context, the documents discuss related topics, but do not contain "
                f"a direct answer to '{query}'."
            )
