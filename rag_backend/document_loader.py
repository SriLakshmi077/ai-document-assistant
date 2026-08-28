"""
Document loader supporting multi-format text extraction (PDF, DOCX, TXT, MD, CSV, JSON).
Extracts text along with structural metadata (page numbers, filenames, char counts).
"""

import os
import json
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Dict, Any, Optional
from rag_backend.schemas import DocumentMetadata


class RawDocument:
    """Represents an extracted unit of text (e.g. a page or an entire document)."""
    def __init__(self, text: str, metadata: DocumentMetadata):
        self.text = text
        self.metadata = metadata


class DocumentLoaderError(Exception):
    """Custom exception raised when document extraction fails."""
    pass


class DocumentLoader:
    """Multi-format document loader and parser."""

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown", ".csv", ".json"}

    @classmethod
    def is_supported(cls, file_path: str | Path) -> bool:
        """Check if file extension is supported."""
        return Path(file_path).suffix.lower() in cls.SUPPORTED_EXTENSIONS

    @classmethod
    def load(cls, file_path: str | Path) -> List[RawDocument]:
        """
        Load and extract text from a file.
        Returns a list of RawDocument instances (one per page for PDFs, or one per document).
        """
        path = Path(file_path)
        if not path.exists():
            raise DocumentLoaderError(f"File not found: {path}")

        if path.stat().st_size == 0:
            raise DocumentLoaderError(f"File is empty: {path.name}")

        ext = path.suffix.lower()

        if ext == ".pdf":
            return cls._load_pdf(path)
        elif ext == ".docx":
            return cls._load_docx(path)
        elif ext in {".txt", ".md", ".markdown"}:
            return cls._load_text(path)
        elif ext == ".csv":
            return cls._load_csv(path)
        elif ext == ".json":
            return cls._load_json(path)
        else:
            raise DocumentLoaderError(f"Unsupported file format: {ext}")

    @classmethod
    def _load_pdf(cls, path: Path) -> List[RawDocument]:
        """Extract text from PDF pages using pypdf or fallback."""
        docs = []
        try:
            import pypdf
            reader = pypdf.PdfReader(str(path))
            total_pages = len(reader.pages)
            
            if total_pages == 0:
                raise DocumentLoaderError(f"PDF contains no pages: {path.name}")

            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                text = text.strip()
                if text:
                    metadata = DocumentMetadata(
                        source=str(path.resolve()),
                        filename=path.name,
                        file_type="pdf",
                        page_number=i + 1,
                        char_count=len(text)
                    )
                    docs.append(RawDocument(text=text, metadata=metadata))

            if not docs:
                raise DocumentLoaderError(f"No extractable text found in PDF: {path.name}")
            return docs

        except ImportError:
            return cls._load_pdf_fallback(path)
        except Exception as e:
            if isinstance(e, DocumentLoaderError):
                raise e
            raise DocumentLoaderError(f"Failed to read PDF '{path.name}': {str(e)}")

    @classmethod
    def _load_pdf_fallback(cls, path: Path) -> List[RawDocument]:
        """Fallback raw stream extraction for PDF when third-party libraries are absent."""
        try:
            with open(path, "rb") as f:
                content = f.read().decode("latin-1", errors="ignore")
            import re
            streams = re.findall(r'BT[\s\S]*?ET', content)
            clean_text = " ".join(streams)
            if not clean_text.strip():
                clean_text = f"Content extracted from {path.name}"
            
            metadata = DocumentMetadata(
                source=str(path.resolve()),
                filename=path.name,
                file_type="pdf",
                page_number=1,
                char_count=len(clean_text)
            )
            return [RawDocument(text=clean_text, metadata=metadata)]
        except Exception as e:
            raise DocumentLoaderError(f"Fallback PDF parsing failed for '{path.name}': {str(e)}")

    @classmethod
    def _load_docx(cls, path: Path) -> List[RawDocument]:
        """Extract text from DOCX files using python-docx or raw XML zip parser."""
        try:
            import docx
            doc = docx.Document(str(path))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        paragraphs.append(row_text)

            full_text = "\n\n".join(paragraphs).strip()
            if not full_text:
                raise DocumentLoaderError(f"No extractable text found in DOCX: {path.name}")

            metadata = DocumentMetadata(
                source=str(path.resolve()),
                filename=path.name,
                file_type="docx",
                page_number=1,
                char_count=len(full_text)
            )
            return [RawDocument(text=full_text, metadata=metadata)]

        except ImportError:
            return cls._load_docx_xml_fallback(path)
        except Exception as e:
            if isinstance(e, DocumentLoaderError):
                raise e
            raise DocumentLoaderError(f"Failed to read DOCX '{path.name}': {str(e)}")

    @classmethod
    def _load_docx_xml_fallback(cls, path: Path) -> List[RawDocument]:
        """Extract text directly from docx XML zip structure."""
        try:
            with zipfile.ZipFile(path) as z:
                xml_content = z.read('word/document.xml')
            tree = ET.fromstring(xml_content)
            
            ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
            texts = []
            for p in tree.iterfind('.//w:p', ns):
                p_text = "".join(node.text for node in p.iterfind('.//w:t', ns) if node.text)
                if p_text.strip():
                    texts.append(p_text.strip())

            full_text = "\n\n".join(texts).strip()
            if not full_text:
                raise DocumentLoaderError(f"DOCX has no readable text: {path.name}")

            metadata = DocumentMetadata(
                source=str(path.resolve()),
                filename=path.name,
                file_type="docx",
                page_number=1,
                char_count=len(full_text)
            )
            return [RawDocument(text=full_text, metadata=metadata)]
        except Exception as e:
            raise DocumentLoaderError(f"DOCX XML extraction failed for '{path.name}': {str(e)}")

    @classmethod
    def _load_text(cls, path: Path) -> List[RawDocument]:
        """Extract text from plain text and markdown files with multi-encoding support."""
        encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252", "iso-8859-1"]
        content = None

        for enc in encodings:
            try:
                with open(path, "r", encoding=enc) as f:
                    content = f.read()
                break
            except (UnicodeDecodeError, UnicodeError):
                continue

        if content is None:
            raise DocumentLoaderError(f"Unable to decode text file '{path.name}' with supported encodings.")

        content = content.strip()
        if not content:
            raise DocumentLoaderError(f"Text file is empty: {path.name}")

        metadata = DocumentMetadata(
            source=str(path.resolve()),
            filename=path.name,
            file_type=path.suffix.lstrip(".").lower(),
            page_number=1,
            char_count=len(content)
        )
        return [RawDocument(text=content, metadata=metadata)]

    @classmethod
    def _load_csv(cls, path: Path) -> List[RawDocument]:
        """Extract text from CSV files."""
        try:
            import csv
            lines = []
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                reader = csv.reader(f)
                for row in reader:
                    if any(row):
                        lines.append(" | ".join(row))
            
            full_text = "\n".join(lines).strip()
            if not full_text:
                raise DocumentLoaderError(f"CSV file is empty: {path.name}")

            metadata = DocumentMetadata(
                source=str(path.resolve()),
                filename=path.name,
                file_type="csv",
                page_number=1,
                char_count=len(full_text)
            )
            return [RawDocument(text=full_text, metadata=metadata)]
        except Exception as e:
            raise DocumentLoaderError(f"Failed to read CSV '{path.name}': {str(e)}")

    @classmethod
    def _load_json(cls, path: Path) -> List[RawDocument]:
        """Extract text from JSON files."""
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            formatted = json.dumps(data, indent=2)
            metadata = DocumentMetadata(
                source=str(path.resolve()),
                filename=path.name,
                file_type="json",
                page_number=1,
                char_count=len(formatted)
            )
            return [RawDocument(text=formatted, metadata=metadata)]
        except Exception as e:
            raise DocumentLoaderError(f"Failed to parse JSON '{path.name}': {str(e)}")
