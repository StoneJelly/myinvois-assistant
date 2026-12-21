from app.corpus import Chunk
from app.generate import ABSTAIN_MESSAGE, ABSTAIN_TOKEN, parse_answer
from app.retrieval import Hit


def hits() -> list[Hit]:
    return [
        Hit(Chunk("faq:20:0", "faq", "FAQ", 20, "client", "cancel within 72 hours", "v"), 1.0),
        Hit(Chunk("specific:49:0", "specific", "Specific", 49, "client", "seven days", "v"), 0.5),
    ]


def test_cited_answer_maps_citations_to_pages():
    answer = parse_answer("Cancel within 72 hours [1].", hits())
    assert not answer.abstained
    assert [c.evidence_id for c in answer.citations] == ["faq:20"]


def test_abstain_token_becomes_abstention():
    answer = parse_answer(ABSTAIN_TOKEN, hits())
    assert answer.abstained and answer.abstain_reason == "model"
    assert answer.text == ABSTAIN_MESSAGE


def test_uncited_answer_is_treated_as_abstention():
    answer = parse_answer("Probably 72 hours.", hits())
    assert answer.abstained and answer.abstain_reason == "no_valid_citation"


def test_out_of_range_citations_are_flagged_not_trusted():
    answer = parse_answer("Cancel within 72 hours [1][7].", hits())
    assert [c.n for c in answer.citations] == [1]
    assert answer.invalid_citations == [7]


def test_only_out_of_range_citations_abstains():
    answer = parse_answer("Cancel within 72 hours [9].", hits())
    assert answer.abstained


def test_think_block_is_stripped():
    answer = parse_answer("<think>hmm [2]</think>Cancel within 72 hours [1].", hits())
    assert [c.n for c in answer.citations] == [1]
