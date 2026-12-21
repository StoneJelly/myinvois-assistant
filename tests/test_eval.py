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
