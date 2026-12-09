# annual-report-analyst

A small tool to speed up reading annual reports and earnings call transcripts.

Annual reports are 300+ pages and most of the time I only need a few things: the numbers, what management said about the next year, the risks and where they're spending money. This lets you load the PDFs, ask questions, and get answers with the page number, so you can quickly check the original.

## How it works

- loads PDFs page by page (PyMuPDF) so every chunk remembers which page it came from
- splits into ~1200 character chunks with some overlap
- embeds them (all-MiniLM-L6-v2 by default, OpenAI optional) and stores in ChromaDB
- for a question, pulls the most relevant chunks (MMR, so you don't get 5 copies of the same paragraph) and the LLM answers only from those, citing `[file p.N]`
- if the answer isn't in the documents it's supposed to say so instead of making something up
- "snapshot" mode pulls out key numbers, guidance, risks and capital allocation into JSON. Anything that doesn't come back in the right format gets dropped.

Runs locally with Ollama by default, so nothing leaves your machine. You can switch to OpenAI in `.env`.

## Setup

```
pip install -r requirements.txt
cp .env.example .env
ollama pull llama3.1
```

## Usage

```
python cli.py ingest docs/asian_paints FY25 --company "Asian Paints"
python cli.py ask "What did management say about volume growth?" --company "Asian Paints" --year FY25
python cli.py snapshot --company "Asian Paints" --year FY25
```

or the UI:
```
streamlit run app.py
```

Annual reports are on company websites / NSE, concall transcripts are usually on the company's investor page or BSE filings.

## Things that don't work great yet

- tables in PDFs come out as plain text, so complex tables lose their structure
- local models are slower and sometimes miss details compared to bigger hosted models
- always double check numbers against the cited page

## TODO

- make a small test set of questions with known answers to measure accuracy
- better table extraction
