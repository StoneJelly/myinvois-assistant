"""Labelling helper: find which pages support a question.

Usage: python -m scripts.find "self-billed e-invoice foreign supplier" [--role staff] [-k 8]
Prints evidence IDs (doc:page) to paste into eval/questions.jsonl.
"""

import argparse

from app.config import settings
from app.corpus import load_chunks
from app.retrieval import BM25Retriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--role", default="staff", choices=["client", "staff"])
    parser.add_argument("-k", type=int, default=8)
    args = parser.parse_args()

    retriever = BM25Retriever(load_chunks(settings.chunks_path))
    for hit in retriever.search(args.query, args.role, args.k):
        c = hit.chunk
        print(f"[{c.evidence_id}] score={hit.score:.1f}  ({c.title}, p.{c.page})")
        print(f"    {c.text[:300]}...\n")


if __name__ == "__main__":
    main()
