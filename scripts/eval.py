"""Retrieval eval: hit@k, evidence recall@k, MRR, permission leakage, latency.

Usage: python -m scripts.eval [--split dev|heldout|all] [--retriever NAME] [-k 5]
Retrievers: bm25, dense, hybrid, rerank.
Answer-level metrics live in scripts.eval_answers.
"""

import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

from app.config import ROOT, settings
from app.corpus import load_chunks
from app.retrieval import Retriever, make_retriever

QUESTIONS_PATH = ROOT / "eval" / "questions.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"
RETRIEVERS = ("bm25", "dense", "hybrid", "rerank")


def load_questions(path: Path, split: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        qs = [json.loads(line) for line in f if line.strip()]
    return qs if split == "all" else [q for q in qs if q["split"] == split]


def evidence_recall(retrieved: list[str], evidence: list[str], mode: str) -> float:
    """'all': share of labelled pages found. 'any': 1 if any alternative page was found."""
    found = [e for e in evidence if e in retrieved]
    if mode == "any":
        return 1.0 if found else 0.0
    return len(found) / len(evidence)


def reciprocal_rank(retrieved: list[str], evidence: list[str]) -> float:
    for rank, eid in enumerate(retrieved, start=1):
        if eid in evidence:
            return 1.0 / rank
    return 0.0


def percentile(values: list[float], p: int) -> float:
    if len(values) < 2:
        return values[0] if values else 0.0
    return statistics.quantiles(values, n=100, method="inclusive")[p - 1]


def run(retriever: Retriever, questions: list[dict], k: int) -> dict:
    per_question, latencies = [], []
    for q in questions:
        start = time.perf_counter()
        hits = retriever.search(q["question"], q["role"], k)
        latencies.append((time.perf_counter() - start) * 1000)
        retrieved = [h.chunk.evidence_id for h in hits]
        row = {"id": q["id"], "type": q["type"], "role": q["role"], "retrieved": retrieved}
        if q["evidence"]:
            row["recall"] = evidence_recall(retrieved, q["evidence"], q["evidence_mode"])
            row["rr"] = reciprocal_rank(retrieved, q["evidence"])
        if q["role"] == "client":
            row["leaked"] = sum(h.chunk.access != "client" for h in hits)
        per_question.append(row)

    answerable = [r for r in per_question if "recall" in r]
    client_rows = [r for r in per_question if "leaked" in r]
    return {
        "answerable": len(answerable),
        "hits": sum(r["recall"] > 0 for r in answerable),
        "evidence_recall": statistics.mean(r["recall"] for r in answerable) if answerable else 0,
        "mrr": statistics.mean(r["rr"] for r in answerable) if answerable else 0,
        "client_queries": len(client_rows),
        "leaky_queries": sum(r["leaked"] > 0 for r in client_rows),
        "latency_ms_p50": percentile(latencies, 50),
        "latency_ms_p95": percentile(latencies, 95),
        "per_question": per_question,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev", choices=["dev", "heldout", "all"])
    parser.add_argument("--retriever", default="bm25", choices=RETRIEVERS)
    parser.add_argument("-k", type=int, default=settings.top_k)
    args = parser.parse_args()

    chunks = load_chunks(settings.chunks_path)
    retriever = make_retriever(args.retriever, chunks, settings)
    questions = load_questions(QUESTIONS_PATH, args.split)
    summary = run(retriever, questions, args.k)

    record = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "retriever": retriever.name,
        "split": args.split,
        "k": args.k,
        "corpus_version": chunks[0].corpus_version,
        "questions": len(questions),
        **summary,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{retriever.name}_{args.split}.json"
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")

    s = summary
    print(f"| Retriever | Split | Hit@{args.k} | Evidence recall@{args.k} | MRR "
          "| Leaky client queries | p50 / p95 ms |")
    print("|---|---|---|---|---|---|---|")
    print(f"| {retriever.name} | {args.split} | {s['hits']}/{s['answerable']} "
          f"| {s['evidence_recall']:.2f} | {s['mrr']:.2f} "
          f"| {s['leaky_queries']}/{s['client_queries']} "
          f"| {s['latency_ms_p50']:.1f} / {s['latency_ms_p95']:.1f} |")
    misses = [r["id"] for r in s["per_question"] if r.get("recall") == 0]
    if misses:
        print(f"\nMisses: {', '.join(misses)}")
    print(f"\nSaved {out.relative_to(ROOT)} (corpus {record['corpus_version']})")


if __name__ == "__main__":
    main()
