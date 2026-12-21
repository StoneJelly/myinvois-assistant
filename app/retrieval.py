"""Retrievers. Permission filtering happens here, before scoring, never in the prompt."""

import re
from dataclasses import dataclass
from typing import Protocol

from rank_bm25 import BM25Okapi

from app.corpus import Chunk

# Which access levels each role may retrieve.
ROLE_ACCESS = {
    "client": {"client"},
    "staff": {"client", "staff"},
}

_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it of on or "
    "should the to what when where which who will with".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    name: str

    def search(self, query: str, role: str, k: int) -> list[Hit]: ...


class BM25Retriever:
    """Keyword baseline. One index per role, so forbidden chunks are never candidates."""

    name = "bm25"

    def __init__(self, chunks: list[Chunk]):
        self._indexes: dict[str, tuple[BM25Okapi, list[Chunk]]] = {}
        for role, allowed in ROLE_ACCESS.items():
            visible = [c for c in chunks if c.access in allowed]
            if visible:
                self._indexes[role] = (BM25Okapi([tokenize(c.text) for c in visible]), visible)

    def search(self, query: str, role: str, k: int) -> list[Hit]:
        if role not in ROLE_ACCESS:
            raise ValueError(f"Unknown role: {role}")
        if role not in self._indexes:
            return []
        index, visible = self._indexes[role]
        scores = index.get_scores(tokenize(query))
        ranked = sorted(range(len(visible)), key=lambda i: scores[i], reverse=True)[:k]
        return [Hit(visible[i], float(scores[i])) for i in ranked if scores[i] > 0]
