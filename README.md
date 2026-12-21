# MyInvois Assistant: cited, permission-aware answers on Malaysia's e-Invoice rules

A support assistant for an accounting firm. Clients ask about LHDN e-Invoice rules and get answers that cite the exact guideline page; staff also see the firm's internal SOP. It says "the documentation doesn't cover this" instead of guessing.

**Demo:** _live URL coming in week 4_ · local: `make serve`

> 🚧 Work in progress, week 2 of 4. All numbers below come from a **13-question draft dev set**, far too small to generalise from. They will be replaced by results on a 150+ question held-out set.

## Results (dev set, 13 questions: 10 answerable, 2 unanswerable, 1 permission test)

**Retrieval** (code-graded against labelled pages)

| Retriever | Hit@5 | Evidence recall@5 | MRR | Client queries that retrieved staff text | p50 / p95 |
|---|---|---|---|---|---|
| BM25 (baseline) | 8/10 | 0.80 | 0.68 | 0/13 | 0.5 / 0.9 ms |
| Dense (bge-small) | 8/10 | 0.80 | 0.68 | 0/13 | 9 / 118 ms |
| **Hybrid (RRF)** | **10/10** | **1.00** | **0.85** | **0/13** | 11 / 114 ms |

BM25 and dense miss *different* questions (BM25: wording mismatch; dense: exact turnover figures), so fusing them recovers both.

**Answers** (hybrid retrieval, local models via Ollama on an RTX 4060, judge: qwen2.5:7b)

| Answer model | Correct | Cites a labelled page | Abstention precision / recall | Invalid citations | p50 / p95 | Cost |
|---|---|---|---|---|---|---|
| **qwen2.5:7b** | **10/10** | 10/10 | 2/2 · 2/3 | 0 | **1.6 / 4.4 s** | $0 (local) |
| qwen3:4b (thinking) | 9/10 | 10/10 | 3/3 · 3/3 | 1 | 12.7 / 21.7 s | $0 (local) |

qwen2.5:7b is the default: faster and more accurate here, but it answered one question it should have refused (see Failures). qwen3:4b refused correctly every time but was 8x slower and got one date wrong. All 20 judged answers were also checked by hand; the judge agreed on all 20.

## Quick start

    git clone <repo> && cd <repo>
    cp .env.example .env
    make setup
    make ingest          # download LHDN PDFs, parse, chunk, embed (~15 s)
    make eval            # retrieval metrics, no LLM needed
    ollama pull qwen2.5:7b
    make eval-answers    # end-to-end answer metrics
    make serve           # API on http://localhost:8000/docs

No `make` on Windows? Run the commands inside the Makefile directly, e.g. `uv run python -m scripts.ingest`.

    curl -X POST localhost:8000/ask -H "X-API-Key: dev-client-key" \
         -H "Content-Type: application/json" \
         -d '{"question": "How long can a supplier cancel a validated e-Invoice?"}'

## How it works

```
corpus.toml ─▶ download ─▶ parse (PyMuPDF / Markdown) ─▶ clean ─▶ page-anchored chunks (+ corpus version)
                                                                    ├─▶ BM25 index per role
                                                                    └─▶ Chroma vectors (bge-small, access metadata)

POST /ask + X-API-Key ─▶ role ─▶ hybrid retrieval, filtered by role ─▶ top 5 passages
                      ─▶ LLM (answer only from passages, cite [n], or INSUFFICIENT_CONTEXT)
                      ─▶ citation check ─▶ answer + cited pages, or abstention
```

- **Corpus:** 3 public LHDN documents (~280 pages, 371 chunks) plus a fictional staff-only SOP.
- **Access control:** the API key decides the role on the server. BM25 uses a separate index per role; Chroma filters by `access` inside the vector query. Staff chunks are never candidates for a client.
- **Citation check:** citations must point to a passage that was actually retrieved. An answer with no valid citation is turned into an abstention.
- **Versioning:** chunks, the vector index and every eval run record a corpus version (hash of parser version, files and chunk settings). Querying a stale index fails loudly.

## Design decisions

| Decision | Options considered | Why this one |
|---|---|---|
| Permission filter | Prompt instruction · post-filter · filter inside retrieval | Filter inside retrieval; a prompt is not access control |
| Role source | Client sends role · server maps API key to role | Server-side; a client can't ask to be staff (tested) |
| Fusion | Weighted score sum · Reciprocal Rank Fusion | RRF uses ranks only, so BM25 and cosine scores need no rescaling |
| Eval labels | Chunk IDs · page IDs | Page IDs (`faq:20`) survive re-chunking |
| LLM | Paid API · free tier · local | Local Ollama: $0 and unlimited eval runs; any OpenAI-compatible endpoint works via `.env` |
| Judge | Same model as answerer · qwen3:4b · qwen2.5:7b | qwen2.5:7b: matched hand grading 20/20. qwen3:4b was rejected (below) |

## Evaluation

- **Test set:** `eval/questions.jsonl`. Target 150+ hand-written questions: ordinary, hard (multi-passage), ~15% unanswerable, and permission tests, split into dev and held-out.
- **Grading:** retrieval, abstention, citation validity and permission leakage are code-graded. Answer correctness uses an LLM judge against a reference answer; every verdict is saved (`judge_raw`) and spot-checked by hand.
- **Reproduce:** `make ingest && make eval` (seconds, no LLM). `make eval-answers` (~1 min on an RTX 4060).

## Failures and limits

- **Answered instead of abstaining (qwen2.5:7b, q011):** asked for the MyInvois API *rate limit*, it answered with the *submission size* limits (5 MB, 100 e-Invoices per submission), which are real but answer a different question. Grounded, but not what was asked.
- **Wrong date (qwen3:4b, q008):** said the >RM100m implementation date was 1 October 2024; the source says 1 August 2024 (1 October is when penalties start). Both dates were in the passage; the model mixed them up.
- **Hallucinated citation (qwen3:4b, q002):** cited passage [47] when only 5 were provided. The citation check dropped it.
- **Over-citation:** answers often cite all 5 passages when 1-2 support the claim. "Cites a labelled page" doesn't catch this; a per-citation support check is planned.
- **Judge failure (qwen3:4b as judge):** with a 1,500-token limit it spent the budget reasoning and returned an empty verdict; with 6,000 tokens it used ~4,000 thinking and failed a correct answer. Missing verdicts are now counted as judge errors, not wrong answers.
- **Labelling error found by the eval:** q001 was first labelled with one supporting page; the model cited two others that also state the rule. The label was fixed. Lesson: one fact often appears on several pages.
- **Tables:** the Specific Guideline's tables are flattened to word runs by PyMuPDF.

## Security and data

Only public LHDN documents plus a fictional SOP. No personal or client data. PDFs are downloaded from hasil.gov.my, not redistributed. Default API keys are for local use only and must be overridden in `.env`.

## What I'd do next

- Grow the question set to 150+ with a held-out split, then re-run every table above.
- Per-citation support check (does each cited passage support its sentence?) to measure over-citation.
- Deploy with a free-tier hosted model and record its latency and cost per correct answer.

## License

MIT for the code. LHDN documents remain © Lembaga Hasil Dalam Negeri Malaysia.
