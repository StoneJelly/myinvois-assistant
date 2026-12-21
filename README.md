# MyInvois Assistant: cited, permission-aware answers on Malaysia's e-Invoice rules

A support assistant for an accounting firm. Clients ask about LHDN e-Invoice rules and get answers that cite the exact guideline page; staff also see the firm's internal SOP. It says "the documents don't cover this" instead of guessing.

**Demo:** _coming in week 2_

> 🚧 Work in progress, week 1 of 4. Numbers below are from a 13-question draft set and will be replaced by the full held-out results.

## Results

| Metric | BM25 baseline | Hybrid (week 3) | How measured |
|---|---|---|---|
| Hit@5 (supporting page in top 5) | 8/10 | | dev set, code-graded against labelled pages |
| Evidence recall@5 | 0.80 | | dev set |
| MRR | 0.68 | | dev set |
| Permission leakage (client queries that retrieved staff text) | 0/13 | | every client query, code-graded |
| Retrieval p50 / p95 | 0.5 / 0.7 ms | | in-process, 13 queries |
| Answer correctness | n/a | | week 2 |
| Abstention precision / recall | n/a | | week 2 |
| Cost per correct answer | n/a | | week 2 |

## Quick start

    git clone <repo> && cd <repo>
    make setup        # uv sync
    make ingest       # download LHDN PDFs, parse + chunk into data/processed/
    make eval         # retrieval metrics on the dev set
    make test

No `make` on Windows? Run the same commands directly, e.g. `uv run python -m scripts.ingest`.

## How it works

```
corpus.toml ─▶ download ─▶ parse (PyMuPDF / Markdown) ─▶ clean ─▶ page-anchored chunks (+ corpus version)
                                                                        │
question + role ─▶ role-scoped index (client | staff) ─▶ BM25 top-k ────┘─▶ [week 2: LLM answer + citations]
```

- **Corpus:** 3 public LHDN documents (e-Invoice Guideline, Specific Guideline, General FAQs; ~280 pages) plus a fictional staff-only SOP.
- **Chunks:** 220-word windows with 40-word overlap, never crossing a page, so every chunk cites one page.
- **Access control:** one index per role. A client query searches an index that contains no staff chunks, so staff text can't be retrieved, whatever the prompt says.
- **Versioning:** each chunk and eval run records a corpus version (hash of parser version, files and chunk settings).

## Design decisions

| Decision | Options considered | Why this one |
|---|---|---|
| Permission filter | Prompt instruction · post-filter results · separate index per role | Filter before retrieval; a prompt is not access control |
| Eval labels | Chunk IDs · page IDs | Page IDs (`faq:20`) survive re-chunking, so labels stay valid when chunk size changes |
| Baseline | Vector search first · BM25 first | BM25 gives a free, deterministic baseline to beat |
| LLM (week 2) | Paid API · free tier · local | Free tier / local Ollama keeps the project at ~RM0 |

## Evaluation

- **Test set:** `eval/questions.jsonl`. Target 150+ hand-written questions: ordinary, hard (multi-passage), ~15% unanswerable, and permission tests. Dev split for tuning; held-out split run once at the end.
- **Grading:** retrieval metrics are code-graded against labelled pages. Answer metrics (week 2) will be code-checked where possible, LLM-judged otherwise, with the judge spot-checked by hand.
- **Reproduce:** `make ingest && make eval` (under 5 seconds, no API key).

## Failures and limits

- **q004 / q009 missed by BM25:** the wording of the question doesn't match the document's wording ("by when ... submit" vs "within seven (7) calendar days"). Vector search should help; to be measured.
- **Tables:** the Specific Guideline has many tables; PyMuPDF flattens them into word runs, which hurts retrieval on data-field questions.
- _More from the full eval._

## Security and data

Only public LHDN documents plus a fictional SOP. No personal or client data. The PDFs are downloaded from hasil.gov.my, not redistributed in this repo.

## What I'd do next

_After week 4._

## License

MIT for the code. LHDN documents remain © Lembaga Hasil Dalam Negeri Malaysia.
