"""Question answering and structured extraction over company filings.

Every answer must cite [source p.N]. Extraction returns a validated
Pydantic object (metrics, guidance, risks), each item with its page.
"""
from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field, ValidationError

from .config import settings
from .store import get_llm, get_vectorstore

QA_PROMPT = """You are an equity research analyst. Answer ONLY from the context.
Cite every fact as [source p.N]. If the context does not contain the answer,
say "Not found in the documents." Keep numbers exactly as written, with units.

Context:
{context}

Question: {question}
Answer:"""


class Metric(BaseModel):
    name: str
    value: str
    period: str = ""
    citation: str = Field(description="e.g. AR_FY25.pdf p.112")


class ExtractedItem(BaseModel):
    text: str
    citation: str


class CompanySnapshot(BaseModel):
    company: str
    year: str
    key_metrics: list[Metric] = []
    management_guidance: list[ExtractedItem] = []
    risk_factors: list[ExtractedItem] = []
    capital_allocation: list[ExtractedItem] = []


EXTRACT_QUERIES = {
    "key_metrics": "revenue, EBITDA, EBITDA margin, net profit, EPS, volume growth, return on capital",
    "management_guidance": "outlook, guidance, expected growth, demand outlook, margin outlook, capex plans",
    "risk_factors": "risks, challenges, competition, raw material inflation, headwinds",
    "capital_allocation": "dividend, capital expenditure, acquisition, new plant, buyback, debt",
}

EXTRACT_PROMPT = """From the context below, extract {field} for {company} ({year}).
Return ONLY valid JSON: a list of objects with keys {keys}.
"citation" must be "<source> p.<page>" taken from the context headers.
Do not invent anything that is not in the context.

Context:
{context}
JSON:"""


def _format(docs) -> str:
    return "\n\n".join(
        f"[{d.metadata.get('source')} p.{d.metadata.get('page')}]\n{d.page_content}" for d in docs)


def retrieve(query: str, company: str | None = None, year: str | None = None, k: int | None = None):
    filt = {}
    if company and year:
        filt = {"$and": [{"company": company}, {"year": year}]}
    elif company:
        filt = {"company": company}
    store = get_vectorstore()
    # MMR returns relevant but non-duplicate chunks
    return store.max_marginal_relevance_search(query, k=k or settings.top_k,
                                               fetch_k=4 * (k or settings.top_k),
                                               filter=filt or None)


def ask(question: str, company: str | None = None, year: str | None = None) -> dict:
    docs = retrieve(question, company, year)
    if not docs:
        return {"answer": "No documents ingested for this filter.", "sources": []}
    msg = get_llm().invoke(QA_PROMPT.format(context=_format(docs), question=question))
    sources = sorted({f"{d.metadata['source']} p.{d.metadata['page']}" for d in docs})
    return {"answer": msg.content, "sources": sources}


def _parse_json_list(text: str) -> list:
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def extract_snapshot(company: str, year: str) -> CompanySnapshot:
    llm = get_llm()
    out = {"company": company, "year": year}
    for field, query in EXTRACT_QUERIES.items():
        keys = '"name","value","period","citation"' if field == "key_metrics" else '"text","citation"'
        docs = retrieve(query, company, year, k=8)
        raw = llm.invoke(EXTRACT_PROMPT.format(field=field.replace("_", " "), company=company,
                                               year=year, keys=keys, context=_format(docs))).content
        model = Metric if field == "key_metrics" else ExtractedItem
        items = []
        for obj in _parse_json_list(raw):
            try:
                items.append(model(**obj))
            except (ValidationError, TypeError):
                continue                       # drop malformed items rather than guess
        out[field] = items
    return CompanySnapshot(**out)
