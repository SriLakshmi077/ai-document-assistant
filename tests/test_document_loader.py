import pytest
from pathlib import Path
from rag_backend.document_loader import DocumentLoader, DocumentLoaderError


def test_is_supported_extensions():
    assert DocumentLoader.is_supported("test.pdf") is True
    assert DocumentLoader.is_supported("test.docx") is True
    assert DocumentLoader.is_supported("test.txt") is True
    assert DocumentLoader.is_supported("test.md") is True
    assert DocumentLoader.is_supported("test.csv") is True
    assert DocumentLoader.is_supported("test.json") is True
    assert DocumentLoader.is_supported("test.exe") is False
    assert DocumentLoader.is_supported("test.jpg") is False


def test_load_text_file(tmp_path):
    sample_txt = tmp_path / "sample.txt"
    sample_txt.write_text("Hello World! This is a test document.", encoding="utf-8")

    docs = DocumentLoader.load(sample_txt)
    assert len(docs) == 1
    assert "Hello World!" in docs[0].text
    assert docs[0].metadata.filename == "sample.txt"
    assert docs[0].metadata.file_type == "txt"
    assert docs[0].metadata.char_count == len(docs[0].text)


def test_load_markdown_file(tmp_path):
    sample_md = tmp_path / "guide.md"
    sample_md.write_text("# Guide Header\n\nContent paragraph here.", encoding="utf-8")

    docs = DocumentLoader.load(sample_md)
    assert len(docs) == 1
    assert "# Guide Header" in docs[0].text
    assert docs[0].metadata.filename == "guide.md"


def test_empty_file_raises_error(tmp_path):
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")

    with pytest.raises(DocumentLoaderError) as exc_info:
        DocumentLoader.load(empty_file)
    assert "empty" in str(exc_info.value).lower()


def test_nonexistent_file_raises_error(tmp_path):
    nonexistent = tmp_path / "ghost.txt"
    with pytest.raises(DocumentLoaderError) as exc_info:
        DocumentLoader.load(nonexistent)
    assert "not found" in str(exc_info.value).lower()


def test_load_json_file(tmp_path):
    sample_json = tmp_path / "data.json"
    sample_json.write_text('{"key": "value", "items": [1, 2, 3]}', encoding="utf-8")

    docs = DocumentLoader.load(sample_json)
    assert len(docs) == 1
    assert "value" in docs[0].text
    assert docs[0].metadata.file_type == "json"


def test_load_csv_file(tmp_path):
    sample_csv = tmp_path / "records.csv"
    sample_csv.write_text("Name,Role,Score\nAlice,Engineer,95\nBob,Designer,88", encoding="utf-8")

    docs = DocumentLoader.load(sample_csv)
    assert len(docs) == 1
    assert "Alice" in docs[0].text
    assert "Engineer" in docs[0].text
