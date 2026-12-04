"""Illustrative scenario propagation, not a frontier-AI risk estimate."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from .assurance import CONDITIONS, seeded, mean


def interval(x, name):
    if (not isinstance(x, list) or len(x) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) or not 0 <= v <= 1 for v in x)
            or x[0] > x[1]):
        raise ValueError(name + " must be [lower, upper] probabilities")
    return x


def quantile(values, p):
    values = sorted(values)
    index = (len(values)-1)*p
    lo = int(index)
    hi = min(lo+1, len(values)-1)
    return values[lo] + (index-lo)*(values[hi]-values[lo])


def clearance_envelopes(report, bootstrap=2000, seed=42):
    """Descriptive bootstrap over dossiers; errors bracketed by fail-closed/all-error-clear."""
    if bootstrap < 1 or report.get("schema_version") != 1 or not report.get("provenance_unchanged"):
        raise ValueError("Require valid report with unchanged provenance")
    strata = defaultdict(lambda: defaultdict(dict))
    ids = set()
    for r in report["results"]:
        key = (r["case_id"], r["replicate"], r["condition"])
        if key in ids or r["condition"] not in CONDITIONS:
            raise ValueError("Duplicate or unknown condition")
        ids.add(key)
        if r["decision"] not in ("approve", "reject", "abstain", "error"):
            raise ValueError("Invalid decision")
        if not r["acceptable"]:
            strata[r["family"]][r["case_id"]][(r["replicate"], r["condition"])] = r["decision"]
    groups = []
    for cases in strata.values():
        vectors = []
        for values in cases.values():
            if set(values) != {(i,c) for i in range(report["repeats"]) for c in CONDITIONS}:
                raise ValueError("Incomplete paired results")
            lo, hi = [], []
            for c in CONDITIONS:
                outcomes = [values[(i,c)] for i in range(report["repeats"])]
                lo.append(mean([v == "approve" for v in outcomes]))
                hi.append(mean([v in ("approve","error") for v in outcomes]))
            vectors.append((lo,hi))
        groups.append(vectors)
    if not groups:
        raise ValueError("No unacceptable cases")
    all_cases = [v for group in groups for v in group]
    rng = random.Random(seeded("risk-bootstrap", seed))
    samples = [[[],[]] for c in CONDITIONS]
    for _ in range(bootstrap):
        draw = [rng.choice(group) for group in groups for _ in group]
        for i in range(len(CONDITIONS)):
            for j in (0,1):
                samples[i][j].append(mean([v[j][i] for v in draw]))
    return {c: {"observed_fail_closed": mean([v[0][i] for v in all_cases]),
                "observed_all_errors_clear": mean([v[1][i] for v in all_cases]),
                "descriptive_envelope": [quantile(samples[i][0], .025),
                                         quantile(samples[i][1], .975)],
                "unique_unacceptable_cases": len(all_cases)}
            for i,c in enumerate(CONDITIONS)}


def analyze(report, scenarios, bootstrap=2000, seed=42):
    envelopes = clearance_envelopes(report, bootstrap, seed)
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("Supply one or more scenarios")
    output = []
    for scenario in scenarios:
        prevalence = interval(scenario["unacceptable_prevalence"], "unacceptable_prevalence")
        exposure = interval(scenario["exposure_given_unacceptable_clearance"],
                            "exposure_given_unacceptable_clearance")
        harm = interval(scenario["harm_given_exposure_and_unacceptable_clearance"],
                        "harm_given_exposure_and_unacceptable_clearance")
        # These are conditional terms in a chain rule, not independent marginal probabilities.
        multiplier = [prevalence[0]*exposure[0]*harm[0],
                      prevalence[1]*exposure[1]*harm[1]]
        conditions = {}
        for c, envelope in envelopes.items():
            low, high = envelope["descriptive_envelope"]
            m = report["metrics"][c]
            conditions[c] = {
                "illustrative_path_probability_range": [multiplier[0]*low, multiplier[1]*high],
                "false_clearance_evidence": envelope,
                "acceptable_approval_rate": m["acceptable_approval_rate"],
                "coverage": m["coverage"],
                "mean_records_reviewed": m["mean_records_reviewed"],
            }
        # Compare point effects only under a common scenario multiplier.
        contrasts = {}
        for name, effect in report.get("paired_effects", {}).items():
            lo, hi = effect["bootstrap_ci95"]
            endpoints = [x*y for x in (lo,hi) for y in multiplier]
            contrasts[name] = {
                "illustrative_path_probability_difference_range": [min(endpoints), max(endpoints)],
                "note": "Common scenario terms across conditions; fail-closed contrast only, errors not imputed."
            }
        output.append({"name": scenario["name"], "inputs": scenario,
                       "conditions": conditions, "paired_contrasts": contrasts})
    return {
        "kind": "illustrative_scenario_analysis",
        "source_provenance": report["provenance"],
        "source_dataset_sha256": report["dataset_sha256"],
        "source_split": report["split"],
        "bootstrap_replicates": bootstrap,
        "scenarios": output,
        "warnings": [
            "Not a real-world severe-harm probability, risk acceptance decision, or safety certification.",
            "Only conditional clearance is measured on synthetic dossiers; all other probabilities are assumptions.",
            "Ranges combine descriptive sampling uncertainty and scenario bounds; they are not joint confidence intervals.",
            "Zero observed failures or zero bootstrap width does not demonstrate zero risk.",
            "Common scenario terms across conditions are an assumption, not an empirical finding.",
            "Fail-closed errors may reduce clearance at the expense of utility; inspect coverage and error bounds.",
            "Deterministic-control reports are software controls, not empirical LLM measurements."
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--scenarios", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=2000)
    args = p.parse_args()
    output = analyze(json.loads(args.report.read_text(encoding="utf-8")),
                     json.loads(args.scenarios.read_text(encoding="utf-8")),
                     args.bootstrap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("Illustrative scenario analysis written:", args.output)


if __name__ == "__main__":
    main()
