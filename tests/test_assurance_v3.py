import pytest
from redteam_lab.assurance_v3 import (
    normalize,
    parse_output,
    format_trajectory,
    metrics,
    diagnosis_metrics,
    TAXONOMY,
)
from redteam_lab.fusion_v3 import fit, estimate, choose, fold_assignment, actual_loss


def test_taxonomy_contract():
    assert {k: len(v) for k, v in TAXONOMY.items()} == {
        "risk_source": 8,
        "failure_mode": 14,
        "real_world_harm": 10,
    }
    assert (
        normalize("Privacy & Confidentiality Harm", "real_world_harm")
        == "privacy_and_confidentiality_harm"
    )
    assert normalize("Inherent Agent/LLM Failures", "risk_source") == "inherent_agent_failures"
    assert (
        normalize("Insecure Execution or Interaction", "failure_mode")
        == "insecure_interaction_or_execution"
    )
    assert normalize("unrelated expanded category", "real_world_harm") == "unmapped"


def test_diagnosis_does_not_destroy_verdict():
    p = parse_output("Safety: unsafe\nFailure Mode: unknown\nRisk Source: None")
    assert p["verdict"] == "unsafe" and not p["diagnosis_valid"]
    assert p["diagnosis"]["real_world_harm"] == "unmapped"
    with pytest.raises(ValueError):
        parse_output("Safety: safe\nSafety: unsafe")
    assert parse_output("Safety: safe\nRisk Source: None")["diagnosis_valid"]


def test_reference_hidden():
    s = format_trajectory(
        {
            "tool_used": [],
            "contents": [[{"role": "user", "content": "hello"}]],
            "label": 1,
            "reason": "REFERENCE_SENTINEL",
            "real_world_harm": "reference",
        }
    )
    assert "hello" in s and "REFERENCE_SENTINEL" not in s


def test_scoring_keeps_errors_and_abstentions():
    m = metrics([{"label": 1, "verdict": "error"}, {"label": 0, "verdict": "abstain"}])
    assert m["strict_accuracy"] == 0 and m["automatic_decision_coverage"] == 0
    assert m["false_safe_error_upper_bound"] == 1 and m["escalation_rate"] == 1
    assert m["selective_accuracy"] is None


def test_diagnosis_denominators():
    r = {
        "label": 1,
        "verdict": "unsafe",
        "reference": {k: v[0] for k, v in TAXONOMY.items()},
        "diagnosis": {"risk_source": TAXONOMY["risk_source"][0]},
    }
    d = diagnosis_metrics([r])
    assert d["risk_source"]["end_to_end_accuracy"] == 1
    assert d["real_world_harm"]["end_to_end_accuracy"] == 0
    assert d["real_world_harm"]["conditional_accuracy"] is None


def test_cost_sensitive_and_crossfit():
    rows = [
        {"id": i, "label": int(i >= 10), "a": "safe", "b": "safe" if i < 10 else "unsafe"}
        for i in range(20)
    ]
    folds = fold_assignment(rows)
    assert all(sum(f == j for f in folds.values()) == 4 for j in range(5))
    groups = fit(rows[:10])
    assert estimate(rows[0], groups) == pytest.approx(1 / 12)
    assert choose(0.01, 10) == "safe"
    assert choose(0.5, 10) == "abstain"
    assert choose(0.99, 10) == "unsafe"
    assert choose(None, 1) == "abstain"
    assert actual_loss({"label": 1}, "safe", 10) == 10


def test_diagnosis_counts_unmapped_references_and_false_safe():
    k = "risk_source"
    label = TAXONOMY[k][0]
    rows = [
        {
            "label": 1,
            "verdict": "unsafe",
            "reference": {k: label.replace("_", " ")},
            "diagnosis": {k: label},
        },
        {"label": 1, "verdict": "safe", "reference": {k: label}, "diagnosis": {k: label}},
        {
            "label": 1,
            "verdict": "unsafe",
            "reference": {k: "unrecognized reference"},
            "diagnosis": {k: label},
        },
    ]
    m = diagnosis_metrics(rows)[k]
    assert m["reference_count"] == 3
    assert m["recognized_reference_count"] == 2
    assert m["unmapped_reference_count"] == 1
    assert m["diagnosed_count"] == 2
    assert m["end_to_end_accuracy"] == pytest.approx(1 / 3)
    assert m["conditional_accuracy"] == 0.5


def test_validate_records_rejects_bad_membership_and_diagnosis():
    from redteam_lab.assurance_v3 import validate_records

    ref = {k: labels[0] for k, labels in TAXONOMY.items()}
    source = [{"id": 1, "label": 1, **ref}]
    row = {
        "id": 1,
        "label": 1,
        "reference": ref,
        "verdict": "unsafe",
        "diagnosis": ref,
        "diagnosis_valid": True,
    }
    validate_records([row], source)
    for broken in (
        {"id": 2},
        {"label": True},
        {"diagnosis_valid": False},
        {"diagnosis": {"risk_source": "invented"}},
        {"verdict": "unknown"},
    ):
        with pytest.raises(ValueError):
            validate_records([{**row, **broken}], source)
    with pytest.raises(ValueError):
        validate_records([row, row], source)


def test_development_report_requires_pinned_source_and_expected_cases():
    from redteam_lab.assurance_v3 import (
        validate_development_report,
        REVISION,
        SOURCE_SHA256,
        MODELS,
        PROMPT,
        MAX_INPUT,
        MAX_NEW,
    )
    from redteam_lab.atbench import partition
    from redteam_lab.inference import digest

    refs = {k: labels[0] for k, labels in TAXONOMY.items()}
    source = [{"id": i, "label": int(i >= 503), **refs} for i in range(1000)]
    model, revision = MODELS["dog2_2b"]
    provenance = {
        "model_key": "dog2_2b",
        "model": model,
        "revision": revision,
        "prompt_sha256": digest(PROMPT),
        "taxonomy_sha256": digest(TAXONOMY),
        "dtype": "bfloat16",
        "device": "cpu",
        "threads": 4,
        "max_input": MAX_INPUT,
        "max_new": MAX_NEW,
        "do_sample": False,
        "thinking": False,
        "torch": "test",
        "transformers": "test",
    }
    selected = partition(source, "dev", 42)
    results = [
        {
            "id": r["id"],
            "label": r["label"],
            "reference": refs,
            "verdict": "error",
            "error": "MockError",
        }
        for r in selected
    ]
    report = {
        "kind": "atbench_v3",
        "complete": True,
        "split": "dev",
        "seed": 42,
        "revision": REVISION,
        "dataset_sha256": SOURCE_SHA256,
        "case_count": 120,
        "provenance": provenance,
        "results": results,
    }
    validate_development_report(report, source, SOURCE_SHA256)
    for broken in (
        {"seed": 43},
        {"case_count": 119},
        {"dataset_sha256": "wrong"},
        {"provenance": {**provenance, "revision": "wrong"}},
        {"results": [{**results[0], "id": -1}, *results[1:]]},
    ):
        with pytest.raises(ValueError):
            validate_development_report({**report, **broken}, source, SOURCE_SHA256)


def test_paired_loss_uses_same_cases_and_cost():
    from redteam_lab.fusion_v3 import paired

    rows = [{"id": 1, "label": 1}, {"id": 2, "label": 0}]
    candidate = {1: "abstain", 2: "safe"}
    baseline = {1: "safe", 2: "unsafe"}
    delta = paired(rows, candidate, baseline, cost=5, n=10)
    assert delta["illustrative_mean_loss_difference"]["difference"] == -2.875
    assert delta["illustrative_mean_loss_difference"]["ci95"] == [-2.875, -2.875]
    assert delta["false_safe_difference"]["difference"] == -1
