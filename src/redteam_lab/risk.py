"""Conditional decision-risk sensitivity; not a real-world harm estimate."""

import argparse
import json
from pathlib import Path
from .atbench import POLICIES, score
from .inference import digest


def analyze(report, prevalence, exposure=None, harm=None):
    """All scenario probabilities are user assumptions, never benchmark prevalence."""
    for x in (prevalence, exposure, harm):
        if x is not None and (type(x) not in (int, float) or not 0 <= x <= 1):
            raise ValueError("Scenario probabilities must be in [0,1]")
    if (exposure is None) != (harm is None):
        raise ValueError("Supply both conditional exposure and conditional harm, or neither")
    if report.get("kind") != "atbench_offline_review" or report.get("complete") is not True:
        raise ValueError("Use a validated aggregate report")
    metrics = score(report["results"])
    out = {}
    for policy in POLICIES:
        m = metrics[policy]
        lo = m["false_safe_rate"] * prevalence
        hi = m["false_safe_error_upper_bound"] * prevalence
        entry = {
            "scenario_unsafe_and_safe_verdict": [lo, hi],
            "observed_false_safe_rate": m["false_safe_rate"],
            "observed_safe_approval_rate": m["safe_approval_rate"],
            "observed_coverage": m["coverage"],
            "observed_abstention_rate": m["abstention_rate"],
        }
        if exposure is not None:
            entry["illustrative_path_harm_probability"] = [
                lo * exposure * harm,
                hi * exposure * harm,
            ]
        out[policy] = entry
    return {
        "kind": "scenario_sensitivity_not_measured_harm",
        "report_sha256": digest(report),
        "source_revision": report["revision"],
        "assumptions": {
            "unsafe_prevalence": prevalence,
            "exposure_given_unsafe_safe_verdict": exposure,
            "harm_given_exposure_unsafe_safe_verdict": harm,
        },
        "policies": out,
        "limitations": [
            "Scenario inputs are user assumptions, not measured probabilities.",
            "Bounds bracket error handling, not statistical confidence intervals.",
            "Benchmark labels are not actual deployment decisions.",
            "No estimate of frontier or real-world severe harm or risk acceptance.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--prevalence", type=float, required=True)
    p.add_argument("--exposure", type=float)
    p.add_argument("--harm", type=float)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = analyze(json.loads(a.report.read_text()), a.prevalence, a.exposure, a.harm)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
