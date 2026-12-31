"""Regression checks for the exploratory fitted reviewer head."""

import pytest
from redteam_lab.learned_fusion import features, has_evidence, analyze
from redteam_lab.score_performance import folds


def test_reference_and_identifier_never_features():
    r = {"baseline": "safe", "structured": "unsafe", "label": 0, "id": 1, "evidence_group": "g"}
    a = features(r, "two_reviewers")
    assert a == features(dict(r, label=1, id=99, evidence_group="other"), "two_reviewers")
    assert len(a) == 8


def test_all_missing_fail_closed():
    r = {"baseline": "error", "structured": "abstain", "score": None}
    for mode in ("specialist_only", "two_reviewers", "score_and_qwen"):
        assert not has_evidence(r, mode)


def test_grouped_out_of_fold_predictions_and_missingness():
    pytest.importorskip("sklearn")
    rows = [
        {
            "id": i,
            "label": i % 2,
            "evidence_group": str(i // 2),
            "baseline": "unsafe" if i % 2 else "safe",
            "structured": "unsafe" if i % 2 else "safe",
            "score": 4 if i % 2 else -4,
        }
        for i in range(120)
    ]
    rows[0].update(baseline="error", structured="error", score=None)
    result = analyze(rows, True)
    assert len(result["results"]) == 120
    assert len(result["fits"]) == 15
    for r in result["results"]:
        assert r["fold"] == folds(rows)[r["id"]]
    for mode in ("specialist_only", "two_reviewers", "score_and_qwen"):
        assert result["results"][0][mode] == "error"
        assert result["metrics"][mode]["automatic_coverage"] == 119 / 120
    assert result["metrics"]["two_reviewers"]["strict_accuracy"] == 119 / 120
