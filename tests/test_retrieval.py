import pytest

from app.corpus import Chunk
from app.retrieval import BM25Retriever
from scripts.eval import evidence_recall, reciprocal_rank


def make_chunk(cid: str, text: str, access: str = "client") -> Chunk:
    doc, page = cid.split(":")
    return Chunk(cid + ":0", doc, doc, int(page), access, text, "test")


@pytest.fixture
def retriever() -> BM25Retriever:
    return BM25Retriever(
        [
            make_chunk("faq:1", "cancel a validated e-invoice within 72 hours"),
            make_chunk("faq:2", "consolidated e-invoice within seven days"),
            make_chunk("sop:1", "internal fee for correcting a rejected e-invoice", "staff"),
        ]
    )


def test_client_never_retrieves_staff_chunks(retriever):
    hits = retriever.search("fee for correcting rejected e-invoice", "client", k=5)
    assert all(h.chunk.access == "client" for h in hits)


def test_staff_can_retrieve_staff_chunks(retriever):
    hits = retriever.search("fee for correcting rejected e-invoice", "staff", k=1)
    assert hits[0].chunk.doc_id == "sop"


def test_unknown_role_is_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.search("anything", "admin", k=5)


def test_evidence_recall_modes():
    assert evidence_recall(["a:1", "b:2"], ["b:2", "c:3"], "any") == 1.0
    assert evidence_recall(["a:1", "b:2"], ["b:2", "c:3"], "all") == 0.5


def test_reciprocal_rank():
    assert reciprocal_rank(["x:1", "a:1"], ["a:1"]) == 0.5
    assert reciprocal_rank(["x:1"], ["a:1"]) == 0.0
