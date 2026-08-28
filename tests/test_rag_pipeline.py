import pytest
import numpy as np
from rag_backend.schemas import DocumentChunk, DocumentMetadata, QueryRequest
from rag_backend.embeddings import EmbeddingEngine
from rag_backend.vector_store import VectorStore
from rag_backend.rag_engine import RAGEngine


@pytest.fixture
def temp_vector_store(tmp_path):
    vs = VectorStore(storage_dir=tmp_path / "vs")
    yield vs
    vs.clear()


@pytest.fixture
def initialized_rag(temp_vector_store):
    emb = EmbeddingEngine()
    
    # Add sample chunks
    meta1 = DocumentMetadata(source="doc1.txt", filename="doc1.txt", file_type="txt", page_number=1, char_count=100)
    chunk1 = DocumentChunk(id="doc1_c0", text="The Innovation Hacks AI Internship 2026 takes place over 8 weeks.", metadata=meta1)

    meta2 = DocumentMetadata(source="doc2.txt", filename="doc2.txt", file_type="txt", page_number=2, char_count=120)
    chunk2 = DocumentChunk(id="doc2_c0", text="Week 02 covers Retrieval-Augmented Generation RAG pipelines and vector search.", metadata=meta2)

    chunks = [chunk1, chunk2]
    vectors = emb.embed_documents([c.text for c in chunks])
    temp_vector_store.add_documents(chunks, vectors)

    rag = RAGEngine(vector_store=temp_vector_store, embedding_engine=emb)
    return rag, temp_vector_store


def test_vector_store_add_and_search(temp_vector_store):
    emb = EmbeddingEngine()
    meta = DocumentMetadata(source="test.txt", filename="test.txt", file_type="txt", page_number=1, char_count=50)
    chunk = DocumentChunk(id="c1", text="Quantum computers use qubits in superposition states.", metadata=meta)
    
    vecs = emb.embed_documents([chunk.text])
    temp_vector_store.add_documents([chunk], vecs)

    stats = temp_vector_store.get_stats()
    assert stats["total_chunks"] == 1
    assert stats["total_documents"] == 1

    # Search for quantum
    q_vec = emb.embed_query("What do quantum computers use?")
    results = temp_vector_store.similarity_search(q_vec, top_k=2)
    assert len(results) == 1
    matched_chunk, score = results[0]
    assert "qubits" in matched_chunk.text
    assert score > 0.3


def test_rag_supported_query(initialized_rag):
    rag, _ = initialized_rag
    req = QueryRequest(query="What does Week 02 cover?", top_k=2, similarity_threshold=0.1)
    res = rag.query(req)

    assert res.is_supported is True
    assert len(res.citations) > 0
    assert res.confidence_score > 0.0
    assert res.citations[0].filename in ["doc1.txt", "doc2.txt"]


def test_rag_unsupported_out_of_domain_query(initialized_rag):
    rag, _ = initialized_rag
    # Query about completely unrelated topic with strict threshold
    req = QueryRequest(query="xyz999 totally unrelated alien astrophysics 12345", top_k=2, similarity_threshold=0.75)
    res = rag.query(req)

    assert res.is_supported is False
    assert "do not have enough information" in res.answer.lower()
    assert len(res.citations) == 0


def test_vector_store_delete_document(temp_vector_store):
    emb = EmbeddingEngine()
    meta1 = DocumentMetadata(source="doc_a.txt", filename="doc_a.txt", file_type="txt", page_number=1)
    chunk1 = DocumentChunk(id="a_0", text="Apple fruit.", metadata=meta1)

    meta2 = DocumentMetadata(source="doc_b.txt", filename="doc_b.txt", file_type="txt", page_number=1)
    chunk2 = DocumentChunk(id="b_0", text="Banana fruit.", metadata=meta2)

    chunks = [chunk1, chunk2]
    vecs = emb.embed_documents([c.text for c in chunks])
    temp_vector_store.add_documents(chunks, vecs)

    assert temp_vector_store.get_stats()["total_documents"] == 2
    deleted = temp_vector_store.delete_document("doc_a.txt")
    assert deleted == 1
    assert temp_vector_store.get_stats()["total_documents"] == 1
    assert temp_vector_store.chunks[0].metadata.filename == "doc_b.txt"
