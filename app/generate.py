"""Answer generation: cited answers from retrieved passages, or an explicit abstention."""

import re
import time
from dataclasses import dataclass, field

from openai import OpenAI

from app.retrieval import Hit, Retriever

ABSTAIN_TOKEN = "INSUFFICIENT_CONTEXT"
ABSTAIN_MESSAGE = "The documentation doesn't cover this."

# Prompt experiments on the dev set (README, "Experiments"): v2 (refuse if passages are only
# related) over-refused; v3 (precise-citation rule) cited better but refused more. v1 kept.
PROMPT_VERSION = "v1"

SYSTEM_PROMPT = f"""You answer questions about Malaysia's e-Invoice rules for an accounting firm.

Rules:
- Use ONLY the numbered passages provided. Do not use outside knowledge.
- After every sentence that states a fact, cite the passage(s) it came from, like [1] or [2][3].
- Be concise: 1-4 sentences.
- If the passages do not contain the answer, reply with exactly {ABSTAIN_TOKEN} and nothing else."""

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_CITE_RE = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class Citation:
    n: int
    chunk_id: str
    evidence_id: str
    title: str
    page: int
    snippet: str


@dataclass
class Answer:
    text: str
    abstained: bool
    abstain_reason: str | None = None
    citations: list[Citation] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0


def format_passages(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{i}] ({h.chunk.title}, page {h.chunk.page})\n{h.chunk.text}"
        for i, h in enumerate(hits, start=1)
    )


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    user = f"Passages:\n\n{format_passages(hits)}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_answer(raw: str, hits: list[Hit]) -> Answer:
    """Turn model output into an Answer. Uncited answers are treated as abstentions."""
    text = _THINK_RE.sub("", raw).strip()
    retrieved = [h.chunk.evidence_id for h in hits]
    if not text or ABSTAIN_TOKEN in text:
        return Answer(ABSTAIN_MESSAGE, True, "model", retrieved=retrieved)

    cited = sorted({int(n) for n in _CITE_RE.findall(text)})
    valid = [n for n in cited if 1 <= n <= len(hits)]
    invalid = [n for n in cited if n not in valid]
    if not valid:
        return Answer(ABSTAIN_MESSAGE, True, "no_valid_citation",
                      invalid_citations=invalid, retrieved=retrieved)

    citations = [
        Citation(n, hits[n - 1].chunk.id, hits[n - 1].chunk.evidence_id, hits[n - 1].chunk.title,
                 hits[n - 1].chunk.page, hits[n - 1].chunk.text[:240])
        for n in valid
    ]
    return Answer(text, False, citations=citations, invalid_citations=invalid, retrieved=retrieved)


class Assistant:
    def __init__(self, retriever: Retriever, client: OpenAI, model: str, top_k: int,
                 max_tokens: int):
        self.retriever = retriever
        self.client = client
        self.model = model
        self.top_k = top_k
        self.max_tokens = max_tokens

    def ask(self, question: str, role: str) -> Answer:
        start = time.perf_counter()
        hits = self.retriever.search(question, role, self.top_k)
        retrieval_ms = (time.perf_counter() - start) * 1000
        if not hits:
            return Answer(ABSTAIN_MESSAGE, True, "no_passages", retrieval_ms=retrieval_ms)

        start = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=build_messages(question, hits),
            temperature=0,
            max_tokens=self.max_tokens,
        )
        answer = parse_answer(response.choices[0].message.content or "", hits)
        answer.generation_ms = (time.perf_counter() - start) * 1000
        answer.retrieval_ms = retrieval_ms
        if response.usage:
            answer.input_tokens = response.usage.prompt_tokens
            answer.output_tokens = response.usage.completion_tokens
        return answer


def build_assistant(settings) -> Assistant:
    from app.corpus import load_chunks
    from app.retrieval import make_retriever

    retriever = make_retriever(settings.retriever, load_chunks(settings.chunks_path), settings)
    client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key,
                    max_retries=settings.llm_max_retries)
    return Assistant(retriever, client, settings.llm_model, settings.top_k,
                     settings.llm_max_tokens)
