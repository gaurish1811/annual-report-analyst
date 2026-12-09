"""Embeddings, vector store and LLM factories (local-first, OpenAI optional)."""
from __future__ import annotations

from functools import lru_cache

from langchain_chroma import Chroma

from .config import settings


@lru_cache
def get_embeddings():
    if settings.embed_provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=settings.embed_model)
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=settings.embed_model)


@lru_cache
def get_vectorstore() -> Chroma:
    return Chroma(collection_name=settings.collection,
                  embedding_function=get_embeddings(),
                  persist_directory=settings.chroma_dir)


@lru_cache
def get_llm():
    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=settings.llm_model, temperature=0)
    from langchain_ollama import ChatOllama
    return ChatOllama(model=settings.llm_model, temperature=0)
