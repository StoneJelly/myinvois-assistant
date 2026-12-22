import pytest

from scripts.eval_answers import parse_verdict


@pytest.mark.parametrize("raw, expected", [
    ("PASS", True),
    ("pass", True),
    ("FAIL", False),
    ("The answer would FAIL if... but it matches. PASS", True),
    ("PASSING", None),
    ("", None),
])
def test_parse_verdict(raw, expected):
    assert parse_verdict(raw) is expected


def test_split_claims_attaches_citations_to_their_sentence():
    from scripts.eval_answers import split_claims

    claims = split_claims("Cancel within 72 hours [1]. After that, issue a credit note [2][3].")
    assert claims == [("Cancel within 72 hours.", [1]),
                      ("After that, issue a credit note.", [2, 3])]


def test_split_claims_citation_after_full_stop_belongs_to_previous_sentence():
    from scripts.eval_answers import split_claims

    claims = split_claims("Within seven calendar days. [1] Penalties start in October. [2]")
    assert [c[1] for c in claims] == [[1], [2]]


def test_split_claims_keeps_uncited_sentences():
    from scripts.eval_answers import split_claims

    assert split_claims("It depends on your turnover.") == [("It depends on your turnover.", [])]
