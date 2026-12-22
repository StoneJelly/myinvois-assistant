"""Retrievers. Permission filtering happens here, before scoring, never in the prompt."""

import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Protocol

import chromadb
import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from rank_bm25 import BM25Okapi

from app.corpus import Chunk

# Which access levels each role may retrieve.
ROLE_ACCESS = {
    "client": {"client"},
    "staff": {"client", "staff"},
}

COLLECTION = "chunks"

_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it of on or "
    "should the to what when where which who will with".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


def check_role(role: str) -> None:
    if role not in ROLE_ACCESS:
        raise ValueError(f"Unknown role: {role}")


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
        check_role(role)
        if role not in self._indexes:
            return []
        index, visible = self._indexes[role]
        scores = index.get_scores(tokenize(query))
        ranked = sorted(range(len(visible)), key=lambda i: scores[i], reverse=True)[:k]
        return [Hit(visible[i], float(scores[i])) for i in ranked if scores[i] > 0]


@cache
def embedder(model_name: str) -> TextEmbedding:
    return TextEmbedding(model_name)


def build_vector_index(chunks: list[Chunk], chroma_dir: Path, model_name: str) -> None:
    """Embed every chunk and (re)create the Chroma collection for this corpus version."""
    client = chromadb.PersistentClient(str(chroma_dir))
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(
        COLLECTION,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"corpus_version": chunks[0].corpus_version, "embed_model": model_name},
    )
    vectors = np.array(list(embedder(model_name).embed([c.text for c in chunks])))
    batch = 1000
    for i in range(0, len(chunks), batch):
        part = chunks[i : i + batch]
        collection.add(
            ids=[c.id for c in part],
            embeddings=vectors[i : i + batch],
            metadatas=[{"access": c.access, "doc_id": c.doc_id, "page": c.page} for c in part],
        )


class DenseRetriever:
    """Embedding search in Chroma. The role filter is part of the vector query itself."""

    name = "dense"

    def __init__(self, chunks: list[Chunk], chroma_dir: Path, model_name: str):
        self._chunks = {c.id: c for c in chunks}
        self._model_name = model_name
        collection = chromadb.PersistentClient(str(chroma_dir)).get_collection(COLLECTION)
        indexed = (collection.metadata or {}).get("corpus_version")
        if indexed != chunks[0].corpus_version:
            raise RuntimeError(
                f"Vector index is for corpus {indexed}, chunks are {chunks[0].corpus_version}. "
                "Run `make ingest`."
            )
        self._collection = collection

    def search(self, query: str, role: str, k: int) -> list[Hit]:
        check_role(role)
        vector = np.array(list(embedder(self._model_name).query_embed(query)))
        result = self._collection.query(
            query_embeddings=vector,
            n_results=k,
            where={"access": {"$in": sorted(ROLE_ACCESS[role])}},
        )
        return [
            Hit(self._chunks[cid], 1.0 - dist)  # cosine distance -> similarity
            for cid, dist in zip(result["ids"][0], result["distances"][0], strict=True)
        ]


class HybridRetriever:
    """Reciprocal Rank Fusion of BM25 and dense results (rank-based, so no score scaling)."""

    name = "hybrid"

    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever, rrf_k: int = 60):
        self._bm25 = bm25
        self._dense = dense
        self._rrf_k = rrf_k

    def search(self, query: str, role: str, k: int) -> list[Hit]:
        pool = k * 4
        fused: dict[str, float] = {}
        chunks: dict[str, Chunk] = {}
        for hits in (self._bm25.search(query, role, pool), self._dense.search(query, role, pool)):
            for rank, hit in enumerate(hits, start=1):
                fused[hit.chunk.id] = fused.get(hit.chunk.id, 0.0) + 1.0 / (self._rrf_k + rank)
                chunks[hit.chunk.id] = hit.chunk
        ranked = sorted(fused, key=fused.get, reverse=True)[:k]
        return [Hit(chunks[cid], fused[cid]) for cid in ranked]


@cache
def cross_encoder(model_name: str) -> TextCrossEncoder:
    return TextCrossEncoder(model_name)


class RerankRetriever:
    """Fetch a wide candidate pool, then re-score each (query, passage) with a cross-encoder."""

    name = "rerank"

    def __init__(self, base: Retriever, model_name: str, pool: int = 20):
        self._base = base
        self._model_name = model_name
        self._pool = pool

    def search(self, query: str, role: str, k: int) -> list[Hit]:
        candidates = self._base.search(query, role, self._pool)
        if not candidates:
            return []
        scores = list(cross_encoder(self._model_name).rerank(
            query, [h.chunk.text for h in candidates]))
        ranked = sorted(zip(candidates, scores, strict=True), key=lambda x: x[1], reverse=True)
        return [Hit(h.chunk, float(score)) for h, score in ranked[:k]]


def make_retriever(name: str, chunks: list[Chunk], settings) -> Retriever:
    if name == "bm25":
        return BM25Retriever(chunks)
    dense = DenseRetriever(chunks, settings.chroma_dir, settings.embed_model)
    if name == "dense":
        return dense
    hybrid = HybridRetriever(BM25Retriever(chunks), dense, settings.rrf_k)
    if name == "hybrid":
        return hybrid
    if name == "rerank":
        return RerankRetriever(hybrid, settings.rerank_model, settings.rerank_pool)
    raise ValueError(f"Unknown retriever: {name}")
