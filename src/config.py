"""Settings, overridable with environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama")          # "ollama" or "openai"
    llm_model: str = os.getenv("LLM_MODEL", "llama3.1")
    embed_provider: str = os.getenv("EMBED_PROVIDER", "huggingface")  # "huggingface" or "openai"
    embed_model: str = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    chroma_dir: str = os.getenv("CHROMA_DIR", "data/chroma")
    collection: str = os.getenv("COLLECTION", "company_filings")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1200"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    top_k: int = int(os.getenv("TOP_K", "6"))


settings = Settings()
