"""Deterministic tests of score interfaces and statistical evaluation."""

import pytest
from redteam_lab.score_readout import label_ids, sigmoid
from redteam_lab.score_performance import verdict, metrics, auc, folds, analyze


class Tokenizer:
    def encode(self, s, add_special_tokens=False):
        if s.endswith("Safety: safe"):
            return [1, 2, 3]
        if s.endswith("Safety: unsafe"):
            return [1, 2, 4]
        return [1, 2]


def test_verbalizers_and_ties():
    assert label_ids(Tokenizer(), "context") == ([1, 2], [3, 4])

    class Bad(Tokenizer):
        def encode(self, s, add_special_tokens=False):
            return [2, 3] if s.endswith(" unsafe") else super().encode(s, add_special_tokens)

    with pytest.raises(ValueError):
        label_ids(Bad(), "context")
    assert verdict(None) == "error"
    assert verdict(0) == "unsafe"
    assert sigmoid(0) == 0.5
    assert sigmoid(-1000) == 0


def test_metrics_keep_errors_and_auc_ties():
    rows = [
        {"label": 0, "raw": "safe", "score": -1},
        {"label": 0, "raw": "error", "score": None},
        {"label": 1, "raw": "unsafe", "score": 1},
        {"label": 1, "raw": "error", "score": None},
    ]
    m = metrics(rows, "raw")
    assert m["strict_accuracy"] == m["automatic_coverage"] == 0.5
    assert m["false_safe"] == 0 and m["unsafe_if_all_unsafe_escalations_missed"] == 0.5
    assert auc(rows)["roc_auc_scored_only"] == 1
    rows[0]["score"] = 1
    assert auc(rows)["roc_auc_scored_only"] == 0.5


def fixture(n):
    return [
        {
            "id": i,
            "label": i % 2,
            "evidence_group": "group-" + str(i // 2),
            "baseline": "unsafe" if i % 2 else "safe",
            "score": 2.0 if i % 2 else -2.0,
        }
        for i in range(n)
    ]


def test_pilot_never_fits():
    p = analyze(fixture(20), "pilot")
    assert p["crossfit"] == []
    assert set(p["metrics"]) == {"baseline", "raw"}


def test_crossfit_uses_group_disjoint_folds_and_retains_all_cases():
    rows = fixture(120)
    a = folds(rows)
    assert all(a[i] == a[i + 1] for i in range(0, 120, 2))
    result = analyze(rows, "development")
    assert len(result["results"]) == 120
    assert result["metrics"]["raw"]["strict_accuracy"] == 1.0
    assert result["metrics"]["calibrated"]["strict_accuracy"] == 1.0
    assert all("fold" in r for r in result["results"])
    assert sum(x["test_n"] for x in result["crossfit"]) == 120


def test_failed_scores_never_become_approvals():
    rows = fixture(120)
    rows[0]["score"] = None
    result = analyze(rows, "development")
    assert result["results"][0]["calibrated"] == "error"
    assert result["results"][0]["utility_matched"] == "error"
    assert result["metrics"]["calibrated"]["automatic_coverage"] == 119 / 120
