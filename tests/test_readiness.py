"""Synthetic unit checks, not benchmark measurements."""

import pytest
from redteam_lab.readiness import policies, summarize, loss, wilson, analyze, validated_pairs
from redteam_lab.atbench import REVISION, SOURCE_SHA256, POLICIES, partition
from redteam_lab.inference import digest
from redteam_lab.specialist import MODEL, MODEL_REVISION


def row(i, y, a, b):
    return dict(id=i, label=y, structured=a, specialist=b)


def test_veto_fail_closed():
    assert policies(row(1, 1, "error", "safe"))["unsafe_veto"] == "abstain"
    assert policies(row(2, 1, "unsafe", "error"))["unsafe_veto"] == "unsafe"
    assert policies(row(3, 0, "safe", "safe"))["unsafe_veto"] == "safe"
    assert policies(row(4, 0, "safe", "unsafe"))["agreement"] == "abstain"


def test_error_cannot_create_safety_evidence():
    rows = [row(0, 0, "error", "safe"), row(1, 1, "error", "unsafe")]
    s = summarize(rows, "structured")
    assert s["false_safe"] == 0
    assert s["unsafe_if_all_escalations_missed"] == 1
    assert s["automatic_coverage"] == 0
    assert not s["development_coverage_gate"]
    assert loss(s, 0.1, 10, 1)["expected_loss"] == pytest.approx(1.25)


def test_loss_uses_class_conditional_rates():
    rows = [row(0, 0, "unsafe", "safe"), row(1, 1, "safe", "unsafe")]
    s = summarize(rows, "structured")
    assert loss(s, 0.01, 10, 0)["expected_loss"] == pytest.approx(1.09)
    assert loss(s, 0.5, 10, 0)["expected_loss"] == pytest.approx(5.5)
    assert summarize(rows, "specialist")["development_coverage_gate"]
    assert wilson(0, 60)[1] > 0


def test_analysis_is_deterministic_and_explicit():
    rows = [row(0, 0, "safe", "safe"), row(1, 1, "safe", "unsafe")]
    a = analyze(rows)
    assert a == analyze(rows)
    assert len(a["scenarios"]) == 45
    assert a["paired_vs_specialist"]["structured"]["false_safe"]["difference"] == 1


def mock_reports():
    rows = [
        {"id": i, "label": i % 2, "risk_source": "r", "failure_mode": "f", "real_world_harm": "h"}
        for i in range(1000)
    ]
    selected = partition(rows, "dev", 42)
    common = dict(
        complete=True,
        split="dev",
        seed=42,
        revision=REVISION,
        dataset_sha256=SOURCE_SHA256,
        case_count=120,
    )
    q = dict(
        common,
        kind="atbench_offline_review",
        policies_sha256=digest(POLICIES),
        provenance={"name": "qwen3.5:9b-q4_K_M", "model_digest": "fixture"},
        results=[dict(r, policy=p, verdict="safe") for r in selected for p in POLICIES],
    )
    g = dict(
        common,
        kind="atbench_specialist",
        provenance={"model": MODEL, "revision": MODEL_REVISION},
        results=[
            dict(
                id=r["id"],
                label=r["label"],
                verdict="safe",
                **{
                    "reference_" + k: r[k]
                    for k in ("risk_source", "failure_mode", "real_world_harm")
                },
            )
            for r in selected
        ],
    )
    return rows, q, g


@pytest.mark.parametrize("fault", ["split", "duplicate", "annotation", "provenance", "missing"])
def test_validation_rejects_incompatible_records(fault):
    rows, q, g = mock_reports()
    assert len(validated_pairs(q, g, rows, SOURCE_SHA256)) == 120
    if fault == "split":
        g["split"] = "confirmation"
    elif fault == "duplicate":
        g["results"].append(g["results"][0])
    elif fault == "annotation":
        g["results"][0]["reference_risk_source"] = "wrong"
    elif fault == "provenance":
        g["provenance"]["revision"] = "wrong"
    else:
        q["results"].pop()
    with pytest.raises(ValueError):
        validated_pairs(q, g, rows, SOURCE_SHA256)
