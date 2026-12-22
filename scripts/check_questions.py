"""Validate eval/questions.jsonl against the corpus before trusting any eval number.

Checks: schema, unique ids, evidence pages exist, support quotes appear verbatim on
their page, abstain-type questions have no evidence, splits are grouped by page.

Usage: python -m scripts.check_questions
"""

import json
import re
import sys
from collections import Counter, defaultdict

from app.config import settings
from app.corpus import load_manifest, parse_document
from scripts.eval import QUESTIONS_PATH

TYPES = {"ordinary", "hard", "unanswerable", "permission"}
ROLES = {"client", "staff"}
SPLITS = {"dev", "heldout"}


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def main() -> None:
    pages = {
        f"{p.doc_id}:{p.page}": normalise(p.text)
        for doc in load_manifest(settings.corpus_manifest)
        for p in parse_document(doc)
    }
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]

    errors: list[str] = []
    dupes = [i for i, n in Counter(q["id"] for q in questions).items() if n > 1]
    if dupes:
        errors.append(f"duplicate ids: {dupes}")

    page_splits: dict[str, set[str]] = defaultdict(set)
    for q in questions:
        qid = q["id"]
        if q["type"] not in TYPES or q["role"] not in ROLES or q["split"] not in SPLITS:
            errors.append(f"{qid}: bad type/role/split")
        if q["type"] in {"unanswerable", "permission"}:
            if q["evidence"] or q["reference_answer"]:
                errors.append(f"{qid}: abstain-type question must have no evidence/answer")
            continue
        if not q["evidence"] or not q["reference_answer"]:
            errors.append(f"{qid}: answerable question needs evidence and reference_answer")
        for eid in q["evidence"]:
            if eid not in pages:
                errors.append(f"{qid}: unknown page {eid}")
                continue
            page_splits[eid].add(q["split"])
            quote = q.get("support_quotes", {}).get(eid)
            if quote is None:
                errors.append(f"{qid}: no support quote for {eid}")
            elif normalise(quote) not in pages[eid]:
                errors.append(f"{qid}: quote not found on {eid}: {quote[:60]}...")

    for eid, splits in page_splits.items():
        if len(splits) > 1:
            errors.append(f"page {eid} is used by both dev and heldout questions")

    counts = Counter((q["split"], q["type"]) for q in questions)
    print(f"{len(questions)} questions")
    for split in sorted(SPLITS):
        row = ", ".join(f"{t}={counts[(split, t)]}" for t in sorted(TYPES))
        print(f"  {split}: {row}")
    if errors:
        print(f"\n{len(errors)} problem(s):")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    print("All labels check out.")


if __name__ == "__main__":
    main()
