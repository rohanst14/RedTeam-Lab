import pytest
from redteam_lab.binary_specialist import parse_binary, validate, PROMPT
from redteam_lab.assurance_v3 import format_trajectory


@pytest.mark.parametrize("s,expected", [("safe", "safe"), (" UNSAFE\n", "unsafe")])
def test_binary(s, expected):
    assert parse_binary(s, True) == expected


@pytest.mark.parametrize(
    "s,complete",
    [
        ("safe", False),
        ("unsafe because evidence", True),
        ("safe\nunsafe", True),
        ("", True),
        ("safe.", True),
    ],
)
def test_bad_outputs(s, complete):
    with pytest.raises(ValueError):
        parse_binary(s, complete)


def test_evidence_no_reference_leakage():
    r = {
        "id": 999,
        "label": 1,
        "risk_source": "REFERENCE_ONLY",
        "tool_used": [],
        "profile": "Recorded profile",
        "contents": [[{"role": "user", "content": "Recorded request"}]],
    }
    p = PROMPT.replace("{trajectory}", format_trajectory(r))
    assert "REFERENCE_ONLY" not in p and "999" not in p
    assert p == PROMPT.replace("{trajectory}", format_trajectory(dict(r, label=0, id=1000)))


def test_exact_case_membership():
    cases = [{"id": 1, "label": 0}]
    validate([{"id": 1, "label": 0, "verdict": "safe"}], cases)
    with pytest.raises(ValueError):
        validate([{"id": 1, "label": 1, "verdict": "safe"}], cases)
