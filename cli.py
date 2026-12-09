"""Command-line interface.

    python cli.py ingest docs/asian_paints FY25 --company "Asian Paints"
    python cli.py ask "What is the capex plan?" --company "Asian Paints" --year FY25
    python cli.py snapshot --company "Asian Paints" --year FY25 > snapshot.json
"""
from __future__ import annotations

import argparse

from src.analyst import ask, extract_snapshot
from src.ingest import ingest


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("ingest"); i.add_argument("folder"); i.add_argument("year"); i.add_argument("--company", required=True)
    a = sub.add_parser("ask"); a.add_argument("question"); a.add_argument("--company"); a.add_argument("--year")
    s = sub.add_parser("snapshot"); s.add_argument("--company", required=True); s.add_argument("--year", required=True)
    args = p.parse_args()

    if args.cmd == "ingest":
        print(f"Ingested {ingest(args.folder, args.company, args.year)} chunks")
    elif args.cmd == "ask":
        res = ask(args.question, args.company, args.year)
        print(res["answer"]); print("\nSources:", "; ".join(res["sources"]))
    else:
        print(extract_snapshot(args.company, args.year).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
