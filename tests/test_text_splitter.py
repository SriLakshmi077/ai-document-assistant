import pytest
from rag_backend.text_splitter import RecursiveCharacterTextSplitter
from rag_backend.document_loader import RawDocument
from rag_backend.schemas import DocumentMetadata


def test_splitter_invalid_overlap():
    with pytest.raises(ValueError):
        RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=150)


def test_split_short_text():
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    text = "This is a short single sentence."
    chunks = splitter.split_text(text)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_split_long_text_recursive():
    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
    text = (
        "Paragraph one is informative and detailed.\n\n"
        "Paragraph two provides additional context on the subject.\n\n"
        "Paragraph three concludes the introductory overview."
    )
    chunks = splitter.split_text(text)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c) <= 150  # Boundary check


def test_split_documents_metadata():
    splitter = RecursiveCharacterTextSplitter(chunk_size=80, chunk_overlap=20)
    meta = DocumentMetadata(
        source="test.txt",
        filename="test.txt",
        file_type="txt",
        page_number=1,
        char_count=200
    )
    doc = RawDocument(
        text="First sentence about technology. Second sentence about AI. Third sentence about data science.",
        metadata=meta
    )
    
    chunks = splitter.split_documents([doc])
    assert len(chunks) >= 1
    assert chunks[0].metadata.filename == "test.txt"
    assert chunks[0].metadata.page_number == 1
    assert chunks[0].id.startswith("test_txt_p1_c")
