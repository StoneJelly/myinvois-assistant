"""End-to-end answer eval: correctness, citation support, abstention, latency, cost.

Usage: python -m scripts.eval_answers [--split dev|heldout|all] [--limit N]

Grading:
- Abstention and cited-evidence checks are code-graded against labels.
- Correctness uses an LLM judge against the reference answer. Spot-check its verdicts
  by hand (they are saved per question) before trusting the number.
"""

import argparse
import json
import re
import time
from dataclasses import asdict
from datetime import datetime

from openai import OpenAI

from app.config import ROOT, settings
from app.generate import _THINK_RE, build_assistant
from scripts.eval import QUESTIONS_PATH, RESULTS_DIR, load_questions, percentile

EXPECT_ABSTAIN = {"unanswerable", "permission"}

JUDGE_PROMPT = """You grade answers against a reference answer.
Question: {question}
Reference answer: {reference}
Candidate answer: {candidate}

Is the candidate factually consistent with the reference and does it contain the key facts?
Ignore citation markers like [1]. Reply with exactly one word: PASS or FAIL."""


def judge(client: OpenAI, question: str, reference: str,
          candidate: str) -> tuple[bool | None, str, int]:
    """Returns (passed, raw verdict, tokens). The raw verdict is saved for hand spot-checks."""
    response = client.chat.completions.create(
        model=settings.judge_model or settings.llm_model,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(
            question=question, reference=reference, candidate=candidate)}],
        temperature=0,
        max_tokens=settings.llm_max_tokens,
    )
    raw = _THINK_RE.sub("", response.choices[0].message.content or "").strip()
    tokens = response.usage.total_tokens if response.usage else 0
    return parse_verdict(raw), raw, tokens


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
    args = parser.parse_args()

    assistant = build_assistant(settings)
    judge_client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
    questions = load_questions(QUESTIONS_PATH, args.split)[: args.limit]

    rows, latencies, judge_tokens = [], [], 0
    for q in questions:
        start = time.perf_counter()
        answer = assistant.ask(q["question"], q["role"])
        latencies.append((time.perf_counter() - start) * 1000)

        row = {"id": q["id"], "type": q["type"], "question": q["question"],
               "expected_abstain": q["type"] in EXPECT_ABSTAIN, **asdict(answer)}
        if not row["expected_abstain"] and not answer.abstained:
            row["correct"], row["judge_raw"], tokens = judge(
                judge_client, q["question"], q["reference_answer"], answer.text)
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

    summary = {
        "answer_correct": ratio(correct, len(answerable)),
        "cites_labelled_page": ratio(sum(r["cites_evidence"] for r in answered), len(answered)),
        "abstention_precision": ratio(sum(r["expected_abstain"] for r in abstained),
                                      len(abstained)),
        "abstention_recall": ratio(sum(r["abstained"] for r in should_abstain),
                                   len(should_abstain)),
        "invalid_citations": sum(len(r["invalid_citations"]) for r in rows),
        "judge_no_verdict": sum("correct" in r and r["correct"] is None for r in rows),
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
