"""
Configuration module for the AI Document / Knowledge Assistant.
Handles environment variables, storage paths, RAG hyperparameters, and LLM settings.
"""

import os
from pathlib import Path
from typing import List, Optional
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Base Directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"
SAMPLE_DOCS_DIR = BASE_DIR / "sample_docs"

# Create required directories
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DOCS_DIR.mkdir(parents=True, exist_ok=True)


class Settings:
    """Application Settings and Configuration."""

    # Project metadata
    PROJECT_NAME: str = "AI Document / Knowledge Assistant"
    VERSION: str = "1.0.0"
    API_V1_PREFIX: str = "/api"

    # Storage Paths
    BASE_DIR: Path = BASE_DIR
    DATA_DIR: Path = DATA_DIR
    UPLOAD_DIR: Path = UPLOAD_DIR
    VECTORSTORE_DIR: Path = VECTORSTORE_DIR
    SAMPLE_DOCS_DIR: Path = SAMPLE_DOCS_DIR

    # Text Chunking Settings
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    SEPARATORS: List[str] = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]

    # Retrieval Settings
    TOP_K: int = int(os.getenv("TOP_K", "4"))
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.30"))

    # Embeddings Provider: "local" (TF-IDF / HuggingFace), "gemini", "openai"
    EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "local")
    SENTENCE_TRANSFORMER_MODEL: str = os.getenv("SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2")

    # LLM Settings: "gemini", "openai", "mock"
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini" if os.getenv("GEMINI_API_KEY") else ("openai" if os.getenv("OPENAI_API_KEY") else "mock"))
    
    # API Keys
    GEMINI_API_KEY: Optional[str] = os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY"))
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")

    # Model Names
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # Server Settings
    HOST: str = os.getenv("HOST", "127.0.0.1")
    PORT: int = int(os.getenv("PORT", "8000"))

    def reload_keys(self):
        """Reload environment variables if changed dynamically."""
        self.GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY"))
        self.OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
        if self.GEMINI_API_KEY:
            self.LLM_PROVIDER = "gemini"
        elif self.OPENAI_API_KEY:
            self.LLM_PROVIDER = "openai"
        else:
            self.LLM_PROVIDER = "mock"


settings = Settings()
