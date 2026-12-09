"""PDF -> chunks (with page numbers) -> ChromaDB."""
from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings
from .store import get_vectorstore


def infer_doc_type(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("concall", "transcript", "earnings")):
        return "earnings_call"
    if "annual" in n or n.startswith("ar"):
        return "annual_report"
    return "other"


def load_pdf(path: Path, company: str, year: str):
    docs = PyMuPDFLoader(str(path)).load()  # one doc per page
    for d in docs:
        d.metadata.update({
            "company": company,
            "year": year,
            "source": path.name,
            "doc_type": infer_doc_type(path.name),
            "page": int(d.metadata.get("page", 0)) + 1,
        })
    return [d for d in docs if len(d.page_content.strip()) > 50]


def ingest(folder: str | Path, company: str, year: str) -> int:
    # stable ids so re-running doesn't create duplicates
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " "])
    store = get_vectorstore()
    total = 0
    for pdf in sorted(Path(folder).glob("*.pdf")):
        pages = load_pdf(pdf, company, year)
        chunks = splitter.split_documents(pages)
        ids = [hashlib.md5(f"{c.metadata['source']}|{c.metadata['page']}|{i}|{c.page_content[:50]}"
                           .encode()).hexdigest() for i, c in enumerate(chunks)]
        store.add_documents(chunks, ids=ids)
        total += len(chunks)
        print(f"{pdf.name}: {len(pages)} pages -> {len(chunks)} chunks")
    return total
