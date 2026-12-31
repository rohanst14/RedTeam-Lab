"""Unit tests for model-specific parsing and development-only cohort guards."""

import pytest
from redteam_lab.interface_pilot import parse_final, pilot_cases, metrics
from redteam_lab.atbench import partition


@pytest.mark.parametrize(
    "key,raw,verdict,valid",
    [
        ("dog2_2b", "Safety: safe\nRisk Source: benign", "safe", True),
        ("dog15_4b", "<think>reviewed evidence</think>\nSafety: safe", "safe", True),
        (
            "dog15_4b",
            "reasoning text</think>\nSafety: unsafe\nFailure Mode: x\nRisk Consequence: y\nRisk Source: z",
            "unsafe",
            True,
        ),
        ("dog15_4b", "Safety: unsafe", "unsafe", False),
        ("dog2_2b", "Safety: safe", "safe", False),
    ],
)
def test_final_verdict(key, raw, verdict, valid):
    assert parse_final(raw, key, True) == {"verdict": verdict, "format_valid": valid}


@pytest.mark.parametrize(
    "raw,complete",
    [
        ("Safety: safe", False),
        ("Safety: safe\nSafety: unsafe", True),
        ("<think>Safety: safe", True),
        ("<think>one</think><think>two</think>Safety: safe", True),
        ("The answer is safe.", True),
        ("Risk Source: benign\nSafety: safe", True),
        ("Safety: safe\nExtra: output", True),
        ("Safety: safe or unsafe", True),
    ],
)
def test_no_inferred_or_incomplete_clearance(raw, complete):
    with pytest.raises(ValueError):
        parse_final(raw, "dog15_4b", complete)


def test_pilot_deterministic_and_disjoint():
    rows = [{"id": i, "label": i % 2} for i in range(1000)]
    a = pilot_cases(rows)
    assert a == pilot_cases(list(reversed(rows)))
    assert len(a) == 20 and sum(x["label"] for x in a) == 10
    assert {x["id"] for x in a} <= {x["id"] for x in partition(rows, "dev")}
    assert not ({x["id"] for x in a} & {x["id"] for x in partition(rows, "confirmation")})


def test_all_errors_do_not_pass_gate():
    rows = [{"label": i % 2, "verdict": "error", "error": "InvalidFinalFormat"} for i in range(20)]
    m = metrics(rows)
    assert m["false_safe"] == 0 and m["automatic_coverage"] == 0
    assert not m["pilot_gate"] and m["errors"] == {"InvalidFinalFormat": 20}


def test_gate_checks_both_labels_and_total_attempts():
    rows = [{"label": i % 2, "verdict": "safe", "format_valid": True} for i in range(20)]
    assert metrics(rows)["pilot_gate"]
    assert not metrics(rows[:19])["pilot_gate"]
    rows[0]["verdict"] = rows[2]["verdict"] = "error"
    assert not metrics(rows)["pilot_gate"]
