# MyInvois Assistant: cited, permission-aware answers on Malaysia's e-Invoice rules

A support assistant for an accounting firm. Clients ask about LHDN e-Invoice rules and get answers that cite the exact guideline page; staff also see the firm's internal SOP. It says "the documentation doesn't cover this" instead of guessing.

**Demo:** _live URL coming in week 4_ · local: `make serve` then open http://localhost:8000

> 🚧 Work in progress, week 3 of 4. Numbers below are on the **dev set (52 questions)** used for tuning. The **held-out set (27 questions)** has not been run yet; it runs once, at the end.

## Results (dev set: 44 answerable, 5 unanswerable, 3 permission tests)

**Answers** (hybrid retrieval top 8, qwen2.5:7b via Ollama on an RTX 4060, judge: qwen2.5:7b)

| Metric | Result | How measured |
|---|---|---|
| Answer correct | **31/44** | LLM judge vs reference answer; 29 verdicts hand-checked, 1 disagreement |
| Abstained when it should (unanswerable + permission) | **8/8** | code-graded |
| Abstentions that were right to abstain | 8/13 | code-graded; 3 of the 5 wrong abstentions followed a retrieval miss |
| Staff-only text retrieved for a client | **0/45** client queries | code-graded at retrieval |
| Cited passage supports its sentence | 65/91 (71%) | LLM judge per (sentence, cited passage) |
| Sentences with at least one supporting citation | 42/48 | same |
| p50 / p95 latency | 1.9 / 3.6 s | end to end, in-process, 52 queries |
| Cost | $0 | local model; 121k input + 2.5k output tokens for the 52-question run |

**Retrieval** (code-graded against labelled pages; "hit" = a supporting page in the top k)

| Retriever | Hit@5 | Evidence recall@5 | MRR | p50 |
|---|---|---|---|---|
| BM25 (baseline) | 31/44 | 0.68 | 0.57 | 0.6 ms |
| Dense (bge-small) | 32/44 | 0.70 | 0.62 | 10 ms |
| Hybrid (RRF) | 36/44 | 0.81 | 0.66 | 11 ms |
| **Hybrid, top 8** (default) | **38/44** @8 | 0.85 | 0.66 | 12 ms |
| Hybrid → bge-reranker-base | 36/44 | 0.81 | 0.70 | 3,450 ms |
| Hybrid → MiniLM-L12 reranker | 38/44 | 0.83 | 0.67 | 1,360 ms |
| Hybrid → MiniLM-L12 reranker, top 8 | 39/44 @8 | 0.85 | 0.68 | 1,330 ms |

BM25 and dense miss different questions, so fusing them helps. A cross-encoder reranker gained at most one question over simply passing 8 passages instead of 5, at ~1.3 s extra per query on CPU, so it is not used.

## Experiments (dev set, one change at a time)

| Change | Correct | Wrong abstentions | Citation support | Verdict |
|---|---|---|---|---|
| Baseline: top 5, prompt v1 | 29/44 | 7 | 55/88 (63%) | |
| **Top 8**, prompt v1 | **31/44** | 5 | 65/91 (71%) | **kept** |
| Top 8, prompt v2 ("refuse if passages are only related") | 23/44 | 14 | 26/35 (74%) | rejected: over-refuses |
| Top 8, prompt v3 ("cite only passages that state the fact") | 29/44 | 9 | 33/44 (75%) | rejected: cleaner citations, more refusals |

Differences of 1-2 questions on a 44-question set are within noise; v2's drop is not. Stricter prompts trade answer rate for citation precision; the fix for over-citation probably belongs in a post-generation check, not the prompt.

**Model comparison** (earlier 13-question draft set; result files in commit c28e71d): qwen2.5:7b 10/10 correct at 1.6 s p50 vs qwen3:4b 9/10 at 12.7 s. qwen3:4b was also rejected as a **judge**: it ran out of tokens mid-reasoning (empty verdicts) or failed correct answers after ~4,000 thinking tokens.

## Quick start

    git clone <repo> && cd <repo>
    cp .env.example .env
    make setup
    make ingest          # download LHDN PDFs, parse, chunk, embed (~15 s)
    make eval            # retrieval metrics, no LLM needed
    ollama pull qwen2.5:7b
    make eval-answers    # end-to-end answer metrics (~3 min on an RTX 4060)
    make serve           # API + docs UI on http://localhost:8000

No `make` on Windows? Run the commands inside the Makefile directly, e.g. `uv run python -m scripts.ingest`.

    curl -X POST localhost:8000/ask -H "X-API-Key: dev-client-key" \
         -H "Content-Type: application/json" \
         -d '{"question": "How long can a supplier cancel a validated e-Invoice?"}'

## How it works

```
corpus.toml ─▶ download ─▶ parse (PyMuPDF / Markdown) ─▶ clean ─▶ page-anchored chunks (+ corpus version)
                                                                    ├─▶ BM25 index per role
                                                                    └─▶ Chroma vectors (bge-small, access metadata)

POST /ask + X-API-Key ─▶ role ─▶ hybrid retrieval (BM25 + dense, RRF), filtered by role ─▶ top 8 passages
                      ─▶ LLM (answer only from passages, cite [n], or INSUFFICIENT_CONTEXT)
                      ─▶ citation check ─▶ answer + cited pages, or abstention
```

- **Corpus:** 3 public LHDN documents (~280 pages) plus a fictional staff-only SOP; 371 chunks.
- **Access control:** the API key decides the role on the server. BM25 keeps a separate index per role; Chroma filters by `access` inside the vector query. Staff chunks are never candidates for a client.
- **Citation check:** citations must point to a retrieved passage. An answer with no valid citation becomes an abstention.
- **Versioning:** chunks, the vector index and every eval run record a corpus version (hash of parser version, files and chunk settings). Eval runs also record top-k and prompt version.

## Design decisions

| Decision | Options considered | Why this one |
|---|---|---|
| Permission filter | Prompt instruction · post-filter · filter inside retrieval | Filter inside retrieval; a prompt is not access control |
| Role source | Client sends role · server maps API key to role | Server-side; a client can't ask to be staff (tested) |
| Fusion | Weighted score sum · Reciprocal Rank Fusion | RRF uses ranks only, so BM25 and cosine scores need no rescaling |
| Reranker | none · bge-reranker-base · MiniLM-L12 | None: top 8 matched it within 1 question at 1% of the latency |
| Eval labels | Chunk IDs · page IDs + verbatim support quote | Page IDs survive re-chunking; quotes are machine-checked against the page |
| LLM | Paid API · free tier · local | Local Ollama: $0 and unlimited eval runs; any OpenAI-compatible endpoint via `.env` |
| Judge | qwen3:4b · qwen2.5:7b | qwen2.5:7b (see Experiments); verdicts saved and hand-checked |

## Evaluation

- **Test set:** `eval/questions.jsonl`, 79 questions: 54 ordinary, 12 hard (need two pages), 7 unanswerable (incl. the near-miss q011) and 6 permission tests. Split into **dev (52)** and **held-out (27)**, grouped by page so no page appears in both splits.
- **How it was written:** questions over the LHDN documents were drafted with LLM help (paraphrased so they don't copy the document's wording), each with a reference answer, supporting pages and a verbatim quote per page. `make check-questions` verifies every quote appears on its labelled page and that splits don't share pages. Then reviewed by hand; the eval itself exposed 3 incomplete labels (a fact stated on more than one page), which were fixed.
- **Grading:** retrieval, abstention, citation validity and permission leakage are code-graded. Correctness and citation support use an LLM judge; every verdict is saved (`judge_raw`) for spot-checks.
- **Reproduce:** `make ingest && make eval` (seconds). `make eval-answers` (~3 min).

## Failures and limits (dev set, final configuration)

13 of 44 answerable questions failed. Where it went wrong:

| Where | Count | Examples |
|---|---|---|
| Retrieval missed → correctly abstained | 3 | q037 salaries & e-invoices (answer is in the Guideline, query matched FAQ pages) |
| Retrieval missed → **answered anyway** | 2 | q047 electricity: retrieved the general consolidated e-invoice rule and said "yes", but electricity providers are an exception |
| Right page retrieved → misread | 6 | q015 confused "contract *for* service" with "contract *of* service"; q018 said "Yes" then quoted the rule that means "No"; q036 missed the subsidiary exception |
| Right page retrieved → refused | 2 | q044, q064 |

- **The dangerous case is "general rule retrieved, exception missed"** (q047, q036): the answer is fluent, cited and wrong. More retrieval depth helps only partly.
- **Over-citation:** 29% of (sentence, citation) pairs cite a passage that doesn't support the sentence. A post-generation filter that drops unsupported citations is the next fix.
- **Near-miss abstention (q011):** "API rate limit" retrieves real *size* limits; with top 5 the model answered with them, with top 8 it abstained.
- **Judge leniency:** of 29 hand-checked verdicts, the judge passed one partial answer (q030 omitted the version numbers).
- **Tables:** the Specific Guideline's tables are flattened to word runs by PyMuPDF.
- **Small set:** 44 answerable dev questions; ±2 questions is noise.

## Security and data

Only public LHDN documents plus a fictional SOP (no real firm or people). PDFs are downloaded from hasil.gov.my, not redistributed. Default API keys are for local use only and must be overridden in `.env`.

## What I'd do next

- Run the held-out set once and report it next to these dev numbers.
- Post-generation citation filter: drop citations the support check rejects (target: citation support > 90% without lowering correctness).
- Deploy with a free-tier hosted model; record its latency and cost per correct answer against the local model.

## License

MIT for the code. LHDN documents remain © Lembaga Hasil Dalam Negeri Malaysia.
