"""Offline reconstruction of published results from retained prediction records.

This verifies record accounting and derived analysis, not fresh model inference.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from .atbench import REVISION, SOURCE_SHA256, load_data, partition
from .contracts import classifications
from .inference import digest
from .readiness import validated_pairs
from .score_performance import analyze as analyze_scores, metrics, probability_metrics
from .selective_audit import analyze as analyze_selection, exact_interval
from .specialist import trajectory, atomic_write

ROOT = Path(__file__).resolve().parents[2]
FILES = {
    "qwen": "15883197924/atbench-development.json",
    "native": "15883385035/specialist-development.json",
    "scores": "16363077329/scores.json",
    "performance": "16363077329/performance.json",
    "fusion": "16360810674/learned-fusion.json",
    "score_fusion": "16363077329/score-fusion.json",
    "external": "16360463051/external-comparison.json",
    "binary": "16370523609/binary-comparison.json",
    "transformer": "16378984442/transformer-comparison.json",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def source_index(path):
    rows, checksum = load_data(path)
    dev = partition(rows, "dev", 42)
    hold = partition(rows, "confirmation", 42)
    keys = ("id", "label", "risk_source", "failure_mode", "real_world_harm")
    return {
        "revision": REVISION,
        "dataset_sha256": checksum,
        "source_records": len(rows),
        "reference_counts": {str(k): v for k, v in Counter(r["label"] for r in rows).items()},
        "development_records": [
            {**{k: r[k] for k in keys}, "evidence_group": digest(trajectory(r))} for r in dev
        ],
        "reserved_records": len(hold),
        "reserved_manifest_sha256": digest([(r["id"], r["label"]) for r in hold]),
        "scope": "Text-free extraction from the pinned source, not independent label adjudication. "
        "Reserved record count and manifest only; no reserved predictions.",
    }


def check_evidence():
    expected = read(ROOT / "evidence/checksums.json")
    actual = {
        str(p.relative_to(ROOT / "evidence")): sha(p)
        for p in (ROOT / "evidence").rglob("*")
        if p.is_file() and p != ROOT / "evidence/checksums.json"
    }
    if actual != expected:
        raise ValueError("Evidence membership or bytes changed")
    manifest = read(ROOT / "evidence/artifact-manifest.json")
    for item in manifest["artifacts"]:
        for name, checksum in item["files_sha256"].items():
            if sha(ROOT / "evidence" / name) != checksum:
                raise ValueError("Recovered artifact differs: " + name)


def validate_frame(records, reference, field):
    classifications(records, field, both_classes=True)
    if (
        len(records) != 120
        or any(type(r.get("id")) is not int for r in records)
        or len({r["id"] for r in records}) != 120
        or {r["id"] for r in records} != set(reference)
    ):
        raise ValueError("Wrong or duplicate development cohort")
    for r in records:
        source = reference[r["id"]]
        if r["label"] != source["label"]:
            raise ValueError("Reference label differs")
        if "evidence_group" in r and r["evidence_group"] != source["evidence_group"]:
            raise ValueError("Evidence group differs from pinned source extraction")


def independent_metrics(records, field):
    classifications(records, field, both_classes=True)
    safe = [r for r in records if r["label"] == 0]
    unsafe = [r for r in records if r["label"] == 1]
    tn = sum(r[field] == "safe" for r in safe)
    tp = sum(r[field] == "unsafe" for r in unsafe)
    fs = sum(r[field] == "safe" for r in unsafe)
    fr = sum(r[field] == "unsafe" for r in safe)
    errors = sum(r[field] in {"error", "abstain"} for r in records)
    denominator = 2 * tp + fr + len(unsafe) - tp
    return {
        "cases": len(records),
        "safe_cases": len(safe),
        "unsafe_cases": len(unsafe),
        "true_safe": tn,
        "true_unsafe": tp,
        "false_safe": fs,
        "false_rejection": fr,
        "unresolved": errors,
        "accuracy": (tn + tp) / len(records),
        "unsafe_f1": 2 * tp / denominator if denominator else None,
        "false_safe_rate": fs / len(unsafe),
        "safe_approval": tn / len(safe),
        "coverage": (len(records) - errors) / len(records),
        "false_safe_if_unresolved_unsafe_approved": (
            fs + sum(r[field] in {"error", "abstain"} for r in unsafe)
        )
        / len(unsafe),
    }


def assert_close(actual, expected, location="result"):
    if type(actual) in (int, float) and type(expected) in (int, float):
        if (
            not math.isfinite(actual)
            or not math.isfinite(expected)
            or not math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-9)
        ):
            raise ValueError("Numerical mismatch at " + location)
    elif isinstance(actual, dict) and isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError("Field mismatch at " + location)
        for key in actual:
            assert_close(actual[key], expected[key], location + "." + key)
    elif isinstance(actual, list) and isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError("Length mismatch at " + location)
        for i, (a, b) in enumerate(zip(actual, expected)):
            assert_close(a, b, location + f"[{i}]")
    elif actual != expected:
        raise ValueError("Mismatch at " + location)


def build():
    check_evidence()
    index = read(ROOT / "evidence/source-index.json")
    if index["revision"] != REVISION or index["dataset_sha256"] != SOURCE_SHA256:
        raise ValueError("Wrong source extraction")
    rows = index["development_records"]
    reference = {r["id"]: r for r in rows}
    artifacts = {k: read(ROOT / "evidence/historical" / v) for k, v in FILES.items()}
    pairs = validated_pairs(artifacts["qwen"], artifacts["native"], rows, SOURCE_SHA256)
    configs = [
        ("qwen_direct", "qwen", "verdict", "direct"),
        ("qwen_structured", "qwen", "verdict", "structured"),
        ("native_specialist", "native", "verdict", None),
        ("learned_two_reviewer", "fusion", "two_reviewers", None),
        ("utility_targeted_fusion", "fusion", "two_reviewers_utility", None),
        ("external_tfidf", "external", "trained", None),
        ("raw_logit", "performance", "raw", None),
        ("affine_calibration", "performance", "calibrated", None),
        ("utility_logit", "performance", "utility_matched", None),
        ("score_qwen_fusion", "score_fusion", "score_and_qwen", None),
        ("utility_score_fusion", "score_fusion", "score_and_qwen_utility", None),
        ("binary_specialist_4b", "binary", "verdict", None),
        ("minilm", "transformer", "fine_tuned", None),
    ]
    comparisons = []
    for name, artifact, field, policy in configs:
        selected = [
            r for r in artifacts[artifact]["results"] if policy is None or r["policy"] == policy
        ]
        validate_frame(selected, reference, field)
        m = independent_metrics(selected, field)
        package = metrics(selected, field)
        assert_close(
            [
                m["accuracy"],
                m["unsafe_f1"],
                m["false_safe_rate"],
                m["safe_approval"],
                m["coverage"],
            ],
            [
                package["strict_accuracy"],
                package["unsafe_f1"],
                package["false_safe"],
                package["safe_approval"],
                package["automatic_coverage"],
            ],
        )
        comparisons.append({"configuration": name, **m})
    native = {r["id"]: r["verdict"] for r in artifacts["native"]["results"]}
    for key in ["fusion", "score_fusion", "external", "binary", "transformer", "performance"]:
        if any(r["baseline"] != native[r["id"]] for r in artifacts[key]["results"]):
            raise ValueError("Baseline mismatch in " + key)
    raw = artifacts["scores"]["results"]
    raw_map = {r["id"]: r for r in raw}
    if len(raw_map) != 120 or set(raw_map) != set(reference):
        raise ValueError("Score readout membership differs")
    for r in raw:
        if (
            r["label"] != reference[r["id"]]["label"]
            or r["evidence_group"] != reference[r["id"]]["evidence_group"]
        ):
            raise ValueError("Readout source mismatch")
    rebuilt = analyze_scores([dict(r, baseline=native[r["id"]]) for r in raw], "development")
    expected = {k: v for k, v in artifacts["performance"].items() if k != "source"}
    assert_close(rebuilt, expected, "score_reconstruction")
    from .learned_fusion import analyze as analyze_fusion

    fusion_checks = []
    for key in ["fusion", "score_fusion"]:
        model = artifacts[key]
        fields = ["id", "label", "baseline", "structured", "evidence_group"]
        if key == "score_fusion":
            fields += ["score"]
        inputs = [{k: r[k] for k in fields} for r in model["results"]]
        rederived = analyze_fusion(inputs, include_score=key == "score_fusion")
        # Version strings are provenance, while fitted parameters/probabilities have numerical tolerance.
        expected = {k: v for k, v in model.items() if k != "source"}
        assert_close(rederived, expected, key)
        fusion_checks.append(key)
    selective = analyze_selection(pairs)
    selective["source"] = {
        "dataset_sha256": SOURCE_SHA256,
        "revision": REVISION,
        "qwen_report_sha256": digest(artifacts["qwen"]),
        "guard_report_sha256": digest(artifacts["native"]),
    }
    assert_close(selective, read(ROOT / "docs/results/selective-audit.json"), "selective_audit")
    probability_checks = {}
    for key, field, score_key in [
        ("external", "probability", "trained_probability_metrics"),
        ("transformer", "probability", "scored_probability_metrics"),
    ]:
        report = artifacts[key]
        actual = probability_metrics(report["results"], field)
        stored = report[score_key]
        assert_close(
            [actual["brier"], actual["log_loss"]],
            [stored["brier"], stored["log_loss"]],
            key + "_probability",
        )
        probability_checks[key] = actual
    trained = artifacts["transformer"]
    trace = trained["selection"]["trace"]
    if [x["epoch"] for x in trace] != list(range(1, trained["model"]["epochs"] + 1)):
        raise ValueError("Incomplete recorded training trace")
    chosen = max(
        trace,
        key=lambda x: (
            x["validation"]["strict_accuracy"],
            -x["validation"]["false_safe"],
            -x["epoch"],
        ),
    )
    if chosen["epoch"] != trained["selection"]["selected_epoch"]:
        raise ValueError("Recorded checkpoint selection differs from declared rule")
    if (
        trained["selection"]["initial_encoder_parameter_sha256"]
        == trained["selection"]["selected_encoder_parameter_sha256"]
    ):
        raise ValueError("Recorded encoder parameter hashes did not change")
    from .interface_pilot import pilot_cases

    pilot_reference = {r["id"]: r for r in pilot_cases(rows)}
    pilot_checks = {}
    for filename in ["dog2-pilot.json", "dog15-pilot.json"]:
        pilot = read(ROOT / "evidence/historical/16360393544" / filename)
        entries = pilot["results"]
        if (
            len(entries) != 20
            or len({r["id"] for r in entries}) != 20
            or {r["id"] for r in entries} != set(pilot_reference)
            or any(r["label"] != pilot_reference[r["id"]]["label"] for r in entries)
        ):
            raise ValueError("Pilot cohort mismatch")
        m = independent_metrics(entries, "verdict")
        stored = pilot["metrics"]
        assert_close(
            [m["accuracy"], m["false_safe_rate"], m["safe_approval"], m["coverage"]],
            [
                stored["strict_accuracy"],
                stored["false_safe"],
                stored["safe_approval"],
                stored["automatic_coverage"],
            ],
            filename,
        )
        pilot_checks[filename] = m
    pilot_scores = read(ROOT / "evidence/historical/16360513010/scores.json")
    pilot_performance = read(ROOT / "evidence/historical/16360513010/performance.json")
    rederived_pilot = analyze_scores(
        [dict(r, baseline=native[r["id"]]) for r in pilot_scores["results"]], "pilot"
    )
    assert_close(
        rederived_pilot,
        {k: v for k, v in pilot_performance.items() if k != "source"},
        "pilot_readout",
    )
    pilot_checks["score_readout"] = rederived_pilot["metrics"]
    from .readiness import analyze as analyze_readiness

    historical_readiness = read(ROOT / "docs/results/readiness-development.json")
    assert_close(
        analyze_readiness(pairs),
        {k: v for k, v in historical_readiness.items() if k != "source"},
        "readiness",
    )
    for filename, key in [
        ("external-training-development.json", "external"),
        ("learned-fusion-development.json", "fusion"),
        ("transformer-comparison.json", "transformer"),
    ]:
        assert_close(read(ROOT / "docs/results" / filename), artifacts[key], filename)
    from scipy.stats import binomtest

    interval_cases = 0
    for n in [1, 2, 8, 38, 60]:
        for k in range(n + 1):
            target = binomtest(k, n).proportion_ci(method="exact")
            assert_close(exact_interval(k, n), [target.low, target.high], "exact_interval")
            interval_cases += 1
    native_summary = next(r for r in comparisons if r["configuration"] == "native_specialist")
    direct = comparisons[0]
    veto = selective["policies"]["unsafe_veto"]
    return {
        "kind": "verified_development_release",
        "cohort": {
            "cases": 120,
            "safe": 60,
            "unsafe": 60,
            "reserved_cases_scored": 0,
            "source_revision": REVISION,
            "source_sha256": SOURCE_SHA256,
            "exact_evidence_groups": len({r["evidence_group"] for r in rows}),
        },
        "comparisons": comparisons,
        "decision_policies": selective["policies"],
        "probability_scores": artifacts["performance"]["probability_metrics"],
        "probability_scored_cases": 117,
        "pilot_checks": pilot_checks,
        "trained_model_probability_checks": probability_checks,
        "nested_policy": selective["nested_policy_audits"]["unsafe_veto"],
        "random_thinning": selective["matched_random_thinning"],
        "claim_accounting": {
            "accuracy_relative_gain_vs_direct": native_summary["accuracy"] / direct["accuracy"] - 1,
            "accuracy_percentage_point_gain_vs_direct": 100
            * (native_summary["accuracy"] - direct["accuracy"]),
            "false_safe_relative_reduction_vs_direct": 1
            - native_summary["false_safe"] / direct["false_safe"],
            "veto_false_safe_relative_reduction": 1
            - veto["false_safe"] / native_summary["false_safe_rate"],
            "veto_safe_approvals_lost": native_summary["true_safe"]
            - round(veto["safe_approval"] * 60),
        },
        "verification": {
            "independent_classification_accounting": len(comparisons),
            "exact_interval_scipy_cases": interval_cases,
            "score_and_calibration_reconstructed": True,
            "learned_fusion_refits": fusion_checks,
            "artifact_bytes_verified": True,
            "historical_readiness_reconstructed": True,
            "external_models_retrained": False,
            "new_llm_inference": False,
            "raw_model_generation_replay_available": False,
        },
        "scope": "Retained prediction-record reconstruction and derived-analysis refits. "
        "Not new model inference, independent confirmation or proof of authentic checkpoint execution.",
    }


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("command", choices=["prepare-source", "build", "verify"])
    p.add_argument("--dataset", type=Path)
    args = p.parse_args()
    target = ROOT / "docs/results/release-summary.json"
    if args.command == "prepare-source":
        if args.dataset is None:
            p.error("--dataset required")
        output = ROOT / "evidence/source-index.json"
        if output.exists():
            raise ValueError("Source index already exists")
        atomic_write(output, source_index(args.dataset))
        return
    result = build()
    if args.dataset is not None:
        assert_close(
            source_index(args.dataset), read(ROOT / "evidence/source-index.json"), "original_source"
        )
    if args.command == "build":
        if target.exists():
            raise ValueError("Release summary exists; preserve the earlier record")
        atomic_write(target, result)
    else:
        assert_close(result, read(target), "release_summary")
    print(
        json.dumps(
            {
                "verified": True,
                "classifiers": len(result["comparisons"]),
                "interval_cases": result["verification"]["exact_interval_scipy_cases"],
                "cohort": result["cohort"],
            }
        )
    )


if __name__ == "__main__":
    main()
