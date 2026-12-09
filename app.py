"""Streamlit UI: ingest filings, ask questions with citations, extract a snapshot.

    streamlit run app.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src.analyst import ask, extract_snapshot
from src.ingest import ingest

st.set_page_config(page_title="Annual Report Analyst", layout="wide")
st.title("AI Annual Report & Earnings Call Analyst")

with st.sidebar:
    st.header("1. Add documents")
    company = st.text_input("Company", "Asian Paints")
    year = st.text_input("Financial year", "FY25")
    files = st.file_uploader("Annual reports / concall transcripts (PDF)", type="pdf",
                             accept_multiple_files=True)
    if st.button("Ingest") and files:
        with tempfile.TemporaryDirectory() as tmp:
            for f in files:
                Path(tmp, f.name).write_bytes(f.getbuffer())
            with st.spinner("Chunking and embedding..."):
                n = ingest(tmp, company, year)
        st.success(f"Stored {n} chunks")

tab_qa, tab_snap = st.tabs(["Ask", "Snapshot"])

with tab_qa:
    q = st.text_input("Question", "What did management say about demand and margins for next year?")
    if st.button("Answer"):
        with st.spinner("Retrieving and answering..."):
            res = ask(q, company, year)
        st.markdown(res["answer"])
        st.caption("Sources: " + "; ".join(res["sources"]))

with tab_snap:
    if st.button("Extract metrics, guidance and risks"):
        with st.spinner("Extracting..."):
            snap = extract_snapshot(company, year)
        st.subheader("Key metrics")
        st.dataframe(pd.DataFrame([m.model_dump() for m in snap.key_metrics]), use_container_width=True)
        for title, items in [("Management guidance", snap.management_guidance),
                             ("Risk factors", snap.risk_factors),
                             ("Capital allocation", snap.capital_allocation)]:
            st.subheader(title)
            for it in items:
                st.markdown(f"- {it.text}  \n  <small>{it.citation}</small>", unsafe_allow_html=True)
        st.download_button("Download JSON", snap.model_dump_json(indent=2),
                           file_name=f"{company}_{year}_snapshot.json")
