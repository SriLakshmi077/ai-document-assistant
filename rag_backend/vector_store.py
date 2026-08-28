"""
Vector Store implementation supporting FAISS and high-performance NumPy Vector Search.
Provides persistence, metadata filtering, chunk retrieval, and index management.
"""

import os
import json
import pickle
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from rag_backend.config import settings
from rag_backend.schemas import DocumentChunk, DocumentMetadata, DocumentInfo


class VectorStore:
    """
    Vector store manager for document chunks and their embedding vectors.
    Supports cosine similarity search, source filtering, persistence, and dynamic updates.
    """

    def __init__(self, storage_dir: Optional[Path] = None):
        self.storage_dir = storage_dir or settings.VECTORSTORE_DIR
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        
        self.chunks: List[DocumentChunk] = []
        self.vectors: np.ndarray = np.empty((0, 384), dtype=np.float32)
        self.faiss_index = None
        self._has_faiss = False
        self._check_faiss()
        self.load()

    def _check_faiss(self):
        """Detect if FAISS is available."""
        try:
            import faiss
            self._faiss = faiss
            self._has_faiss = True
        except ImportError:
            self._faiss = None
            self._has_faiss = False

    def add_documents(self, new_chunks: List[DocumentChunk], new_vectors: np.ndarray):
        """Add new chunks and their corresponding embedding vectors into the index."""
        if not new_chunks or len(new_vectors) == 0:
            return

        if len(new_chunks) != len(new_vectors):
            raise ValueError(f"Mismatch: {len(new_chunks)} chunks vs {len(new_vectors)} vectors.")

        new_vectors = np.array(new_vectors, dtype=np.float32)
        norms = np.linalg.norm(new_vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        new_vectors = new_vectors / norms

        if len(self.chunks) == 0:
            self.vectors = new_vectors
            self.chunks = list(new_chunks)
        else:
            if self.vectors.shape[1] != new_vectors.shape[1]:
                self.vectors = new_vectors
                self.chunks = list(new_chunks)
            else:
                self.vectors = np.vstack([self.vectors, new_vectors])
                self.chunks.extend(new_chunks)

        self._rebuild_faiss_index()
        self.save()

    def _rebuild_faiss_index(self):
        """Rebuild FAISS IndexFlatIP if FAISS is available."""
        if self._has_faiss and len(self.vectors) > 0:
            dim = self.vectors.shape[1]
            self.faiss_index = self._faiss.IndexFlatIP(dim)
            self.faiss_index.add(self.vectors)
        else:
            self.faiss_index = None

    def similarity_search(
        self,
        query_vector: np.ndarray,
        top_k: int = 4,
        threshold: float = 0.0,
        filter_sources: Optional[List[str]] = None
    ) -> List[Tuple[DocumentChunk, float]]:
        """
        Retrieve top-k most similar document chunks matching the query vector.
        Returns list of (DocumentChunk, similarity_score) sorted in descending order of similarity.
        """
        if len(self.chunks) == 0 or len(self.vectors) == 0:
            return []

        query_vec = np.array(query_vector, dtype=np.float32).flatten()
        q_norm = np.linalg.norm(query_vec)
        if q_norm > 0:
            query_vec = query_vec / q_norm
        else:
            return []

        if query_vec.shape[0] != self.vectors.shape[1]:
            return []

        scores = np.dot(self.vectors, query_vec)
        scores = np.clip(scores, -1.0, 1.0)
        normalized_scores = (scores + 1.0) / 2.0

        valid_indices = []
        for i, chunk in enumerate(self.chunks):
            if filter_sources and chunk.metadata.filename not in filter_sources:
                continue
            if normalized_scores[i] >= threshold:
                valid_indices.append(i)

        if not valid_indices:
            return []

        valid_indices.sort(key=lambda idx: normalized_scores[idx], reverse=True)
        top_indices = valid_indices[:top_k]

        results = [(self.chunks[i], float(normalized_scores[i])) for i in top_indices]
        return results

    def delete_document(self, filename: str) -> int:
        """Remove all chunks associated with a filename. Returns count of deleted chunks."""
        indices_to_keep = [i for i, chunk in enumerate(self.chunks) if chunk.metadata.filename != filename]
        deleted_count = len(self.chunks) - len(indices_to_keep)

        if deleted_count > 0:
            if indices_to_keep:
                self.chunks = [self.chunks[i] for i in indices_to_keep]
                self.vectors = self.vectors[indices_to_keep]
            else:
                self.chunks = []
                self.vectors = np.empty((0, self.vectors.shape[1] if len(self.vectors) > 0 else 384), dtype=np.float32)

            self._rebuild_faiss_index()
            self.save()

        return deleted_count

    def get_document_info_list(self) -> List[DocumentInfo]:
        """Aggregate and return summaries for all indexed files."""
        doc_map: Dict[str, Dict[str, Any]] = {}

        for chunk in self.chunks:
            meta = chunk.metadata
            fn = meta.filename
            if fn not in doc_map:
                doc_map[fn] = {
                    "filename": fn,
                    "file_type": meta.file_type,
                    "file_size_bytes": 0,
                    "total_chunks": 0,
                    "total_characters": 0,
                    "indexed_at": meta.created_at
                }
            doc_map[fn]["total_chunks"] += 1
            doc_map[fn]["total_characters"] += meta.char_count

        return [DocumentInfo(**info) for info in doc_map.values()]

    def clear(self):
        """Clear all stored vectors and documents from memory and disk."""
        self.chunks = []
        self.vectors = np.empty((0, 384), dtype=np.float32)
        self.faiss_index = None

        chunks_file = self.storage_dir / "chunks.json"
        vectors_file = self.storage_dir / "vectors.npz"

        if chunks_file.exists():
            chunks_file.unlink()
        if vectors_file.exists():
            vectors_file.unlink()

    def save(self, directory: Optional[Path] = None):
        """Save chunks metadata and vectors to disk."""
        target_dir = directory or self.storage_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        chunks_data = [chunk.model_dump() for chunk in self.chunks]
        with open(target_dir / "chunks.json", "w", encoding="utf-8") as f:
            json.dump(chunks_data, f, indent=2)

        np.savez_compressed(target_dir / "vectors.npz", vectors=self.vectors)

    def load(self, directory: Optional[Path] = None):
        """Load chunks metadata and vectors from disk."""
        target_dir = directory or self.storage_dir
        chunks_file = target_dir / "chunks.json"
        vectors_file = target_dir / "vectors.npz"

        if chunks_file.exists() and vectors_file.exists():
            try:
                with open(chunks_file, "r", encoding="utf-8") as f:
                    chunks_data = json.load(f)
                self.chunks = [DocumentChunk(**item) for item in chunks_data]

                with np.load(vectors_file) as npz:
                    self.vectors = npz["vectors"]

                self._rebuild_faiss_index()
            except Exception as e:
                self.clear()

    def get_stats(self) -> Dict[str, Any]:
        """Return vector store statistics."""
        unique_docs = len(set(c.metadata.filename for c in self.chunks))
        return {
            "total_documents": unique_docs,
            "total_chunks": len(self.chunks),
            "vector_dimension": self.vectors.shape[1] if len(self.vectors) > 0 else 0,
            "faiss_enabled": self._has_faiss and self.faiss_index is not None
        }
