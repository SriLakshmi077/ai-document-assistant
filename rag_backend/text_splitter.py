"""
Recursive character text splitter with configurable chunk size, overlap, and metadata preservation.
"""

from typing import List, Optional
from rag_backend.schemas import DocumentChunk, DocumentMetadata
from rag_backend.document_loader import RawDocument


class RecursiveCharacterTextSplitter:
    """
    Splits text recursively using a hierarchy of separators to keep semantic blocks together.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        separators: Optional[List[str]] = None
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", "? ", "! ", "; ", " ", ""]
        
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})")

    def split_text(self, text: str) -> List[str]:
        """Split a single string of text into chunks."""
        text = text.strip()
        if not text:
            return []

        if len(text) <= self.chunk_size:
            return [text]

        return self._split_recursive(text, self.separators)

    def _split_recursive(self, text: str, separators: List[str]) -> List[str]:
        """Internal recursive splitting logic."""
        final_chunks: List[str] = []
        separator = separators[-1]
        new_separators = []

        for i, sep in enumerate(separators):
            if sep == "":
                separator = ""
                break
            if sep in text:
                separator = sep
                new_separators = separators[i + 1:]
                break

        splits = text.split(separator) if separator != "" else list(text)

        good_splits: List[str] = []
        for s in splits:
            if separator != "" and s:
                good_splits.append(s)
            elif separator == "":
                good_splits.append(s)

        current_doc: List[str] = []
        current_len = 0

        for piece in good_splits:
            piece_len = len(piece) + (len(separator) if current_doc and separator else 0)
            
            if current_len + piece_len <= self.chunk_size:
                current_doc.append(piece)
                current_len += piece_len
            else:
                if current_doc:
                    combined = separator.join(current_doc) if separator else "".join(current_doc)
                    if combined.strip():
                        final_chunks.append(combined.strip())
                    
                    while current_doc and current_len > self.chunk_overlap:
                        popped = current_doc.pop(0)
                        current_len -= len(popped) + (len(separator) if separator else 0)

                if len(piece) > self.chunk_size:
                    if new_separators:
                        sub_chunks = self._split_recursive(piece, new_separators)
                        final_chunks.extend(sub_chunks)
                    else:
                        for start_idx in range(0, len(piece), self.chunk_size - self.chunk_overlap):
                            sub = piece[start_idx:start_idx + self.chunk_size].strip()
                            if sub:
                                final_chunks.append(sub)
                else:
                    current_doc.append(piece)
                    current_len += len(piece) + (len(separator) if separator else 0)

        if current_doc:
            combined = separator.join(current_doc) if separator else "".join(current_doc)
            if combined.strip():
                final_chunks.append(combined.strip())

        return final_chunks

    def split_documents(self, documents: List[RawDocument]) -> List[DocumentChunk]:
        """
        Split a list of RawDocuments into a list of DocumentChunks with consistent metadata.
        """
        all_chunks: List[DocumentChunk] = []

        for doc_idx, doc in enumerate(documents):
            text_chunks = self.split_text(doc.text)
            total_chunks = len(text_chunks)

            clean_filename = doc.metadata.filename.replace(" ", "_").replace(".", "_")

            for chunk_idx, chunk_text in enumerate(text_chunks):
                chunk_id = f"{clean_filename}_p{doc.metadata.page_number or 1}_c{chunk_idx}"
                
                chunk_meta = DocumentMetadata(
                    source=doc.metadata.source,
                    filename=doc.metadata.filename,
                    file_type=doc.metadata.file_type,
                    page_number=doc.metadata.page_number,
                    chunk_index=chunk_idx,
                    total_chunks=total_chunks,
                    char_count=len(chunk_text),
                    created_at=doc.metadata.created_at
                )

                all_chunks.append(
                    DocumentChunk(
                        id=chunk_id,
                        text=chunk_text,
                        metadata=chunk_meta
                    )
                )

        return all_chunks
