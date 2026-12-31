"""Synthetic tests for frozen plans and paired decision analysis."""

import pytest
from redteam_lab.atbench import REVISION, SOURCE_SHA256, partition
from redteam_lab.interface_pilot import MODELS
from redteam_lab.interface_confirmation import freeze, validate_freeze
from redteam_lab.paired_study import exact_paired, joint_false_safe, evaluate_pairs
from redteam_lab.inference import digest


def reports():
    rows = [{"id": i, "label": i % 2} for i in range(1000)]
    dev = partition(rows, "dev", 42)
    out = []
    for key in ("dog2_2b", "dog15_4b"):
        out.append(
            {
                "kind": "interface_development_v4",
                "split": "dev",
                "complete": True,
                "revision": REVISION,
                "dataset_sha256": SOURCE_SHA256,
                "manifest_sha256": digest([(r["id"], r["label"]) for r in dev]),
                "provenance": {"model_key": key, "revision": MODELS[key][1]},
                "results": [dict(r, verdict="unsafe" if r["label"] else "safe") for r in dev],
            }
        )
    return rows, *out


def test_freeze_binds_data_reports_criteria_and_code():
    rows, a, b = reports()
    plan = freeze(
        a,
        b,
        rows,
        SOURCE_SHA256,
        0.05,
        0.2,
        "Prespecified utility margin and escalation budget for benchmark evaluation.",
        "a" * 40,
    )
    assert validate_freeze(plan, a, b, rows, SOURCE_SHA256) == digest(plan)
    assert plan["source_hashes"]["paired_study.py"]
    assert plan["manifest_sha256"] == digest(
        [(r["id"], r["label"]) for r in partition(rows, "confirmation", 42)]
    )
    b["results"][0]["verdict"] = "error"
    with pytest.raises(ValueError):
        validate_freeze(plan, a, b, rows, SOURCE_SHA256)


def test_freeze_rejects_failed_development():
    rows, a, b = reports()
    for r in b["results"][:10]:
        r["verdict"] = "error"
    with pytest.raises(ValueError):
        freeze(
            a,
            b,
            rows,
            SOURCE_SHA256,
            0.05,
            0.2,
            "Prespecified utility margin and escalation budget for benchmark evaluation.",
            "a" * 40,
        )


def test_paired_test_and_dependence():
    rows = [{"id": i, "label": 1, "specialist": "safe", "structured": "unsafe"} for i in range(6)]
    rows += [
        {"id": 6, "label": 1, "specialist": "safe", "structured": "safe"},
        {"id": 7, "label": 1, "specialist": "unsafe", "structured": "unsafe"},
        {"id": 8, "label": 0, "specialist": "safe", "structured": "safe"},
    ]
    d = exact_paired(rows, "unsafe_veto", "specialist", 1, "safe")
    assert d["candidate_only"] == 0 and d["baseline_only"] == 6
    assert d["p_two_sided"] is None
    assert d["status"] == "not_applicable_nested_approval"
    j = joint_false_safe(rows)
    assert j["observed_joint"] == 0.125
    assert j["independence_product"] == pytest.approx(0.109375)
    assert j["conditional_4b_false_safe_given_2b_false_safe"] == pytest.approx(1 / 7)
    out = evaluate_pairs(rows, "dev")
    assert len(out["scenarios"]) == 45
    assert out["false_safe_difference"]["difference"] == -0.75
    with pytest.raises(ValueError):
        evaluate_pairs(rows, "confirmation")
