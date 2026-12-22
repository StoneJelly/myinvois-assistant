"""End-to-end answer eval: correctness, citation support, abstention, latency, cost.

Usage: python -m scripts.eval_answers [--split dev|heldout|all] [--limit N] [--throttle S]

Grading:
- Abstention and cited-evidence checks are code-graded against labels.
- Correctness uses an LLM judge against the reference answer.
- Citation support: an LLM judge checks every (sentence, cited passage) pair.
Every judge verdict is saved per question; spot-check them by hand before trusting a number.
"""

import argparse
import json
import re
import time
from dataclasses import asdict
from datetime import datetime

from openai import OpenAI

from app.config import ROOT, settings
from app.corpus import load_chunks
from app.generate import _THINK_RE, PROMPT_VERSION, Answer, build_assistant
from scripts.eval import QUESTIONS_PATH, RESULTS_DIR, load_questions, percentile

EXPECT_ABSTAIN = {"unanswerable", "permission"}

JUDGE_PROMPT = """You grade answers against a reference answer.
Question: {question}
Reference answer: {reference}
Candidate answer: {candidate}

Is the candidate factually consistent with the reference and does it contain the key facts?
Ignore citation markers like [1]. Reply with exactly one word: PASS or FAIL."""

SUPPORT_PROMPT = """Does the passage support the claim? The claim is supported only if the
passage states it (paraphrase is fine). Related but different facts do not count.
Passage: {passage}
Claim: {claim}

Reply with exactly one word: PASS (supported) or FAIL (not supported)."""

_CITE_RE = re.compile(r"\[(\d+)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"])")
_TRAILING_CITES_RE = re.compile(r"([.!?])\s*((?:\[\d+\])+)")


def ask_judge(client: OpenAI, prompt: str) -> tuple[bool | None, str, int]:
    """Returns (passed, raw verdict, tokens). The raw verdict is saved for hand spot-checks."""
    response = client.chat.completions.create(
        model=settings.judge_model or settings.llm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=settings.llm_max_tokens,
    )
    raw = _THINK_RE.sub("", response.choices[0].message.content or "").strip()
    tokens = response.usage.total_tokens if response.usage else 0
    return parse_verdict(raw), raw, tokens


def split_claims(text: str) -> list[tuple[str, list[int]]]:
    """Split an answer into sentences, each with the citation numbers attached to it.

    A citation group right after a sentence's full stop ("... validation. [1]") belongs
    to that sentence.
    """
    # Move trailing citation groups before the full stop: "days. [1] Next" -> "days [1]. Next"
    text = _TRAILING_CITES_RE.sub(r" \2\1", text.strip())
    claims: list[tuple[str, list[int]]] = []
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        cites = [int(n) for n in _CITE_RE.findall(sentence)]
        claim = re.sub(r"\s+([.!?,])", r"\1", re.sub(r"\s+", " ", _CITE_RE.sub("", sentence)))
        claim = claim.strip()
        if claim and claim not in ".!?":
            claims.append((claim, cites))
    return claims


def check_citation_support(client: OpenAI, answer: Answer,
                           chunk_text: dict[str, str]) -> tuple[list[dict], int]:
    by_n = {c.n: c for c in answer.citations}
    checks, tokens = [], 0
    for claim, cites in split_claims(answer.text):
        for n in sorted(set(cites)):
            if n not in by_n:  # invalid citation, already counted separately
                continue
            passage = chunk_text[by_n[n].chunk_id]
            supported, raw, used = ask_judge(
                client, SUPPORT_PROMPT.format(passage=passage, claim=claim))
            tokens += used
            checks.append({"claim": claim, "n": n, "evidence_id": by_n[n].evidence_id,
                           "supported": supported, "judge_raw": raw})
        if not cites:
            checks.append({"claim": claim, "n": None, "evidence_id": None,
                           "supported": None, "judge_raw": "uncited"})
    return checks, tokens


def parse_verdict(raw: str) -> bool | None:
    """The last PASS/FAIL word wins; None if the judge gave no verdict (a judge error)."""
    verdicts = re.findall(r"\b(PASS|FAIL)\b", raw.upper())
    return verdicts[-1] == "PASS" if verdicts else None


def ratio(num: int, den: int) -> str:
    return f"{num}/{den}" if den else "n/a"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev", choices=["dev", "heldout", "all"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--throttle", type=float, default=0.0,
                        help="min seconds between answer calls (free-tier per-minute limits)")
    args = parser.parse_args()

    assistant = build_assistant(settings)
    chunk_text = {c.id: c.text for c in load_chunks(settings.chunks_path)}
    judge_client = OpenAI(base_url=settings.judge_base_url or settings.llm_base_url,
                          api_key=settings.judge_api_key or settings.llm_api_key,
                          max_retries=settings.llm_max_retries)
    questions = load_questions(QUESTIONS_PATH, args.split)[: args.limit]

    rows, latencies, judge_tokens = [], [], 0
    last_call = 0.0
    for q in questions:
        time.sleep(max(0.0, args.throttle - (time.perf_counter() - last_call)))
        last_call = start = time.perf_counter()
        answer = assistant.ask(q["question"], q["role"])
        latencies.append((time.perf_counter() - start) * 1000)

        row = {"id": q["id"], "type": q["type"], "question": q["question"],
               "expected_abstain": q["type"] in EXPECT_ABSTAIN, **asdict(answer)}
        if not row["expected_abstain"] and not answer.abstained:
            row["correct"], row["judge_raw"], tokens = ask_judge(
                judge_client, JUDGE_PROMPT.format(question=q["question"],
                                                  reference=q["reference_answer"],
                                                  candidate=answer.text))
            judge_tokens += tokens
            row["citation_checks"], tokens = check_citation_support(
                judge_client, answer, chunk_text)
            judge_tokens += tokens
            cited = {c.evidence_id for c in answer.citations}
            row["cites_evidence"] = bool(cited & set(q["evidence"]))
        rows.append(row)
        print(f"{q['id']}: abstained={answer.abstained} correct={row.get('correct')} "
              f"{latencies[-1] / 1000:.1f}s")

    answerable = [r for r in rows if not r["expected_abstain"]]
    answered = [r for r in answerable if not r["abstained"]]
    abstained = [r for r in rows if r["abstained"]]
    should_abstain = [r for r in rows if r["expected_abstain"]]
    correct = sum(r.get("correct") is True for r in answerable)
    in_tok = sum(r["input_tokens"] for r in rows)
    out_tok = sum(r["output_tokens"] for r in rows)
    cost = (in_tok * settings.llm_input_price + out_tok * settings.llm_output_price) / 1e6
    pairs = [c for r in answered for c in r["citation_checks"] if c["n"] is not None]
    uncited = [c for r in answered for c in r["citation_checks"] if c["n"] is None]
    claims: dict[tuple[str, str], bool] = {}
    for r in answered:
        for c in r["citation_checks"]:
            if c["n"] is not None:
                key = (r["id"], c["claim"])
                claims[key] = claims.get(key, False) or c["supported"] is True

    summary = {
        "answer_correct": ratio(correct, len(answerable)),
        "cites_labelled_page": ratio(sum(r["cites_evidence"] for r in answered), len(answered)),
        "abstention_precision": ratio(sum(r["expected_abstain"] for r in abstained),
                                      len(abstained)),
        "abstention_recall": ratio(sum(r["abstained"] for r in should_abstain),
                                   len(should_abstain)),
        "citation_support": ratio(sum(c["supported"] is True for c in pairs), len(pairs)),
        "claims_with_supporting_citation": ratio(sum(claims.values()), len(claims)),
        "uncited_claims": len(uncited),
        "invalid_citations": sum(len(r["invalid_citations"]) for r in rows),
        "judge_no_verdict": sum("correct" in r and r["correct"] is None for r in rows)
        + sum(c["supported"] is None for c in pairs),
        "latency_s_p50": round(percentile(latencies, 50) / 1000, 1),
        "latency_s_p95": round(percentile(latencies, 95) / 1000, 1),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "judge_tokens": judge_tokens,
        "cost_usd": round(cost, 4),
        "cost_per_correct_usd": round(cost / correct, 5) if correct else None,
    }
    record = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "split": args.split,
        "retriever": settings.retriever,
        "top_k": settings.top_k,
        "prompt_version": PROMPT_VERSION,
        "model": settings.llm_model,
        "judge_model": settings.judge_model or settings.llm_model,
        "corpus_version": json.loads(settings.manifest_path.read_text())["corpus_version"],
        "questions": len(rows),
        "summary": summary,
        "per_question": rows,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model_tag = settings.llm_model.replace(":", "-").replace("/", "-")
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_answers_{model_tag}_{args.split}.json"
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n| Metric | Result |\n|---|---|")
    for key, value in summary.items():
        print(f"| {key} | {value} |")
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
