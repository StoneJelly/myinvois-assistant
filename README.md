# MyInvois Assistant: cited, permission-aware answers on Malaysia's e-Invoice rules

A support assistant for an accounting firm. Clients ask about LHDN e-Invoice rules and get answers that cite the exact guideline page; staff also see the firm's internal SOP. It says "the documentation doesn't cover this" instead of guessing.

**Live demo:** https://myinvois-assistant.onrender.com (free tier: the first question after idle can take ~1 min to wake the server) · local: `make serve`

## Results: held-out set (27 questions, run once, never used for tuning)

Deployed configuration: hybrid retrieval (BM25 + bge-small, RRF, top 8) → **Gemini 3.5 Flash-Lite**. Judge: qwen2.5:7b (local).

| Metric | Result | How measured |
|---|---|---|
| **Answer correct** | **20/22** | LLM judge vs reference answer; all 22 verdicts hand-checked, 0 disagreements |
| **Abstained when it should** (unanswerable + permission) | **5/5** | code-graded |
| Abstentions that were right to abstain | 5/6 | code-graded; the 1 wrong abstention followed a retrieval miss |
| **Staff-only text retrieved for a client** | **0/26** client queries | code-graded at retrieval |
| Cited passage supports its sentence | 39/45 (87%) | LLM judge per (sentence, cited passage) |
| Retrieval hit@8 (hybrid vs BM25 baseline) | 19/22 vs 14/22 | code-graded against labelled pages |
| p50 / p95 latency | 1.3 / 9.7 s | end to end; p95 includes free-tier 429 retries |
| Cost per correct answer | **$0.0011** | 62.4k input + 1.2k output tokens at $0.30 / $2.50 per 1M (Gemini 3.5 Flash-Lite list price, Dec 2026); $0 on the free tier |

## Results: dev set (52 questions, used for tuning)

**Answer model comparison** (same retrieval, same judge)

| Answer model | Correct | Abstained when it should | Citation support | Uncited sentences | p50 |
|---|---|---|---|---|---|
| qwen2.5:7b (local, Ollama, RTX 4060) | 31/44 | 8/8 | 65/91 (71%) | 19 | 1.9 s |
| **Gemini 3.5 Flash-Lite** (free tier) | **35/44** | 8/8 | **64/74 (86%)** | **0** | **1.1 s** |

Gemini is deployed (a laptop GPU can't serve a public demo); qwen2.5:7b stays the free, offline default for development and eval runs.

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

## Experiments (dev set, qwen2.5:7b, one change at a time)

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
    make serve           # demo page + API on http://localhost:8000

Or with Docker (the image builds the index, so start-up needs no downloads):

    docker build -t myinvois-assistant .
    docker run -p 7860:7860 -e DEMO_MODE=true       -e LLM_BASE_URL=http://host.docker.internal:11434/v1 myinvois-assistant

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
- **Deployment:** Docker image on Render's free tier (`render.yaml`): 512 MB RAM, ~420 MB used under a 6-request burst (tested locally with the same limits before deploying). The public demo page (`/demo/ask`, `DEMO_MODE`) lets visitors pick a role and is rate-limited per visitor (6/min, 40/day) and globally (400/day) so the free LLM quota can't be drained; `/ask` keeps API-key auth.

## Design decisions

| Decision | Options considered | Why this one |
|---|---|---|
| Permission filter | Prompt instruction · post-filter · filter inside retrieval | Filter inside retrieval; a prompt is not access control |
| Role source | Client sends role · server maps API key to role | Server-side; a client can't ask to be staff (tested) |
| Fusion | Weighted score sum · Reciprocal Rank Fusion | RRF uses ranks only, so BM25 and cosine scores need no rescaling |
| Reranker | none · bge-reranker-base · MiniLM-L12 | None: top 8 matched it within 1 question at 1% of the latency |
| Eval labels | Chunk IDs · page IDs + verbatim support quote | Page IDs survive re-chunking; quotes are machine-checked against the page |
| LLM | Local qwen2.5:7b · Gemini 3.5 Flash-Lite | Gemini for the live demo (35/44 vs 31/44 on dev, 86% vs 71% citation support); local Ollama for $0 unlimited dev/eval runs. One OpenAI-compatible client serves both |
| Hosting | Hugging Face Spaces · Render · Cloud Run · Vercel | Render free tier: Docker Spaces now need a paid plan, Cloud Run needs a card, Vercel's function size limit is far below the ~3 GB image |
| Judge | qwen3:4b · qwen2.5:7b | qwen2.5:7b (see Experiments); verdicts saved and hand-checked |

## Evaluation

- **Test set:** `eval/questions.jsonl`, 79 questions: 54 ordinary, 12 hard (need two pages), 7 unanswerable (incl. the near-miss q011) and 6 permission tests. Split into **dev (52)** and **held-out (27)**, grouped by page so no page appears in both splits.
- **How it was written:** questions over the LHDN documents were drafted with LLM help (paraphrased so they don't copy the document's wording), each with a reference answer, supporting pages and a verbatim quote per page. `make check-questions` verifies every quote appears on its labelled page and that splits don't share pages. Then reviewed by hand; the eval itself exposed 3 incomplete labels (a fact stated on more than one page), which were fixed.
- **Grading:** retrieval, abstention, citation validity and permission leakage are code-graded. Correctness and citation support use an LLM judge; every verdict is saved (`judge_raw`) for spot-checks.
- **Reproduce:** `make ingest && make eval` (seconds). `make eval-answers` (~3 min).

## Failures and limits

**Held-out (Gemini):** 2 of 22 failed, both after a retrieval miss: q035 answered with the wrong turnover band's date instead of the new-business rule; q032 abstained.

**Dev (qwen2.5:7b):** 13 of 44 answerable questions failed. Where it went wrong:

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
- **Small set:** 22 answerable held-out questions; ±2 questions is noise. The held-out score (20/22) is higher than dev (35/44) with the same model, which is within what a set this small can swing.
- **Free-tier limits:** Gemini's free tier rate-limits per minute (eval runs use `--throttle 6.5`); the demo sleeps after 15 min idle.

## Security and data

Only public LHDN documents plus a fictional SOP (no real firm or people). PDFs are downloaded from hasil.gov.my at build time, not redistributed in this repo. The Gemini key is a host secret, never committed; production API keys are generated by Render. The demo's per-visitor limit keys on the proxy-appended client IP (caller-supplied `X-Forwarded-For` entries are ignored; tested), with a global daily cap as backstop.

## What I'd do next

- Post-generation citation filter: drop citations the support check rejects (target: citation support > 95% without lowering correctness).
- Exception-aware retrieval: when a general rule is retrieved, also retrieve sections that carve out exceptions (the main cause of confident wrong answers).
- Grow the held-out set to 100+ questions so differences of a few points become measurable.

## License

MIT for the code. LHDN documents remain © Lembaga Hasil Dalam Negeri Malaysia.
