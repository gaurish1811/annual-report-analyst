# AI Annual Report & Earnings Call Analyst

A **RAG pipeline** for first-pass company research. Drop in annual reports and earnings-call transcripts (PDF); ask questions and get answers **with page citations**, or extract a structured snapshot of **key metrics, management guidance, risk factors and capital allocation**.

Runs fully local by default (Ollama + open-source embeddings); OpenAI is optional.

## How it works

```
PDFs -> page-level loading (PyMuPDF, keeps page numbers)
     -> chunking (1,200 chars, 150 overlap)
     -> embeddings (all-MiniLM-L6-v2 or OpenAI)
     -> ChromaDB (persistent, filtered by company + year)
Question -> MMR retrieval (relevant and non-duplicate chunks)
         -> LLM answers ONLY from context, citing [file p.N]
Snapshot -> targeted retrieval per field -> JSON -> Pydantic validation
```

Design choices:
- **Citations on every fact** so an analyst can verify numbers in the original filing in seconds.
- **Grounding prompt** with "Not found in the documents" fallback to reduce hallucination.
- **Pydantic validation**: malformed items from the LLM are dropped, not guessed.
- **Idempotent ingestion**: stable chunk IDs, so re-ingesting a file doesn't duplicate it.
- **Metadata filters** (company, year, document type) to keep answers to the right filing.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
ollama pull llama3.1            # local model (or set LLM_PROVIDER=openai)
```

## Use

```bash
# CLI
python cli.py ingest docs/asian_paints FY25 --company "Asian Paints"
python cli.py ask "What did management guide for volume growth?" --company "Asian Paints" --year FY25
python cli.py snapshot --company "Asian Paints" --year FY25

# Web app
streamlit run app.py
```

Annual reports are on company investor pages and NSE/BSE; concall transcripts are on company websites and BSE filings.

## Example questions

- What were revenue, EBITDA margin and net profit, and how did they change year on year?
- What did management say about raw-material costs and pricing?
- What are the capex plans and where is the money going?
- Which risks does the company highlight about competition?

## Evaluation

Build a small test set (questions with known answers and pages from the filing) and measure: answer accuracy, correct-citation rate, and "not found" behaviour on questions the documents can't answer. _Add your results here._

## Limitations

- Tables inside PDFs are extracted as text; complex tables may lose structure.
- Local models are slower and less precise than large hosted models.
- Always verify numbers against the cited page before using them.
