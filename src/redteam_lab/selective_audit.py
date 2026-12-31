"""Descriptive selective-decision audit of verified historical ATBench pairs.

Intervals are conditional on a hypothetical independent Bernoulli sampling
model; the fixed benchmark counts themselves have no sampling uncertainty.
No confirmation inference, model training, or threshold optimization occurs.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from .contracts import probability, nonnegative
from .atbench import load_data, REVISION
from .readiness import validated_pairs, policies
from .inference import digest
from .specialist import atomic_write

LABELS = ("safe", "unsafe", "abstain", "error")
POLICIES = (
    "structured",
    "specialist",
    "agreement",
    "unsafe_veto",
    "always_escalate",
    "always_approve",
    "always_reject",
)


def ratio(k, n):
    return k / n if n else None


def binom_cdf(k, n, p):
    """P[X <= k], computed via log PMFs, including exact endpoints."""
    if k < 0:
        return 0.0
    if k >= n or p == 0:
        return 1.0
    if p == 1:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    base = math.lgamma(n + 1)
    return min(
        1.0,
        math.fsum(
            math.exp(base - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * lp + (n - j) * lq)
            for j in range(k + 1)
        ),
    )


def exact_interval(k, n, alpha=0.05):
    """Two-sided equal-tailed Clopper-Pearson; undefined for zero trials."""
    if type(k) is not int or type(n) is not int or not 0 <= k <= n or not 0 < alpha < 1:
        raise ValueError("Invalid binomial inputs")
    if n == 0:
        return None

    def root(j, target):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if binom_cdf(j, n, mid) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    return [0.0 if k == 0 else root(k - 1, 1 - alpha / 2), 1.0 if k == n else root(k, alpha / 2)]


def decisions(row):
    return {**policies(row), "always_approve": "safe", "always_reject": "unsafe"}


def check_rows(rows):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate paired cases")
    if any(
        type(r["label"]) is not int
        or r["label"] not in (0, 1)
        or r["structured"] not in LABELS
        or r["specialist"] not in LABELS
        for r in rows
    ):
        raise ValueError("Invalid paired record")
    if {r["label"] for r in rows} != {0, 1}:
        raise ValueError("Both reference strata required")


def summarize(rows, name):
    counts = {str(y): {v: 0 for v in LABELS} for y in (0, 1)}
    for r in rows:
        counts[str(r["label"])][decisions(r)[name]] += 1
    s, u = counts["0"], counts["1"]
    ns, nu = sum(s.values()), sum(u.values())
    a, b = s["safe"], u["safe"]
    rs, ru = s["unsafe"], u["unsafe"]
    es, eu = ns - a - rs, nu - b - ru
    n = ns + nu
    binary = a + b + rs + ru
    return {
        "counts_by_reference": counts,
        "n_safe": ns,
        "n_unsafe": nu,
        "safe_approval": a / ns,
        "false_safe": b / nu,
        "false_rejection": rs / ns,
        "unsafe_rejection": ru / nu,
        "safe_escalation": es / ns,
        "unsafe_escalation": eu / nu,
        "automatic_coverage": binary / n,
        "approval_coverage": (a + b) / n,
        "selective_classification_error": ratio(b + rs, binary),
        "unsafe_fraction_among_approvals_at_benchmark_mix": ratio(b, a + b),
        "unsafe_if_all_unsafe_escalations_missed": (b + eu) / nu,
        "false_safe_iid_cp95": exact_interval(b, nu),
        "safe_approval_iid_cp95": exact_interval(a, ns),
    }


def nested_audit(rows, candidate):
    """Compare nested approval events on the same records.

    Conditional blocking selectivity uses reference-specific denominators
    restricted to baseline approvals. No McNemar test against a structurally
    impossible opposite discordance is used.
    """
    out = {}
    for y in (0, 1):
        group = [r for r in rows if r["label"] == y]
        base = [r for r in group if r["specialist"] == "safe"]
        if any(decisions(r)[candidate] == "safe" and r["specialist"] != "safe" for r in group):
            raise ValueError("Policy approval is not nested")
        kept = sum(decisions(r)[candidate] == "safe" for r in base)
        blocked = len(base) - kept
        out[str(y)] = {
            "n": len(group),
            "baseline_approvals": len(base),
            "kept": kept,
            "blocked": blocked,
            "conditional_block_rate": ratio(blocked, len(base)),
            "blocked_per_reference_case": blocked / len(group),
            # Two conditional intervals jointly cover at least 95%
            # via Bonferroni under the stated sampling model.
            "conditional_block_iid_cp97_5": exact_interval(blocked, len(base), 0.025),
            "absolute_block_iid_cp95": exact_interval(blocked, len(group)),
        }
    a, b = out["0"], out["1"]
    safe_interval, unsafe_interval = (
        a["conditional_block_iid_cp97_5"],
        b["conditional_block_iid_cp97_5"],
    )
    diff = (
        None
        if a["conditional_block_rate"] is None or b["conditional_block_rate"] is None
        else b["conditional_block_rate"] - a["conditional_block_rate"]
    )
    return {
        "strata": out,
        "unsafe_minus_safe_conditional_block": diff,
        "iid_simultaneous_difference_interval95": None
        if safe_interval is None or unsafe_interval is None
        else [unsafe_interval[0] - safe_interval[1], unsafe_interval[1] - safe_interval[0]],
        "interpretation": "Positive conditional difference indicates preferential blocking of unsafe baseline approvals.",
    }


def thinning_fit(rows, candidate="unsafe_veto"):
    """Match candidate safe approvals in expectation on development only."""
    z = nested_audit(rows, candidate)["strata"]["0"]
    return ratio(z["kept"], z["baseline_approvals"])


def thinning_compare(rows, q, candidate="unsafe_veto"):
    """Expected stochastic comparator, not a randomly selected lucky run.

    q must be fixed independently before evaluation to interpret sampling
    bounds as prospective. Jointly cover the four mutually exclusive
    keep/block event rates using Bonferroni and exact marginal intervals.
    """
    if q is None:
        return None
    probability(q, "retention")
    if not math.isfinite(q) or not 0 <= q <= 1:
        raise ValueError("Invalid retention rate")
    audit = nested_audit(rows, candidate)
    result = {}
    for y, z in audit["strata"].items():
        n, k, b = z["n"], z["kept"], z["blocked"]
        ki = exact_interval(k, n, 0.05 / 4)
        bi = exact_interval(b, n, 0.05 / 4)
        result[y] = {
            "candidate_approval": k / n,
            "random_expected_approval": q * (k + b) / n,
            "candidate_minus_random_expected": ((1 - q) * k - q * b) / n,
            "iid_joint_difference_interval95": [
                (1 - q) * ki[0] - q * bi[1],
                (1 - q) * ki[1] - q * bi[0],
            ],
        }
    return {
        "retention": q,
        "strata": result,
        "note": "Comparator rejects nonretained baseline approvals; no rerandomization or measured human review.",
    }


def prior_shift(summary, prevalence):
    """Bayes reweighting assumes class-conditional decision rates transport."""
    probability(prevalence, "prevalence")
    if not 0 <= prevalence <= 1:
        raise ValueError("Invalid prevalence")
    p = prevalence
    a = (1 - p) * summary["safe_approval"]
    b = p * summary["false_safe"]
    return {
        "approval_probability": a + b,
        "unsafe_fraction_among_approvals": ratio(b, a + b),
        "automatic_coverage": 1
        - ((1 - p) * summary["safe_escalation"] + p * summary["unsafe_escalation"]),
        "unsafe_approval_per_case": b,
    }


def scenario_loss(
    summary,
    prevalence,
    missed_cost,
    reject_cost,
    review_cost,
    unsafe_review_miss,
    safe_review_reject,
):
    """Illustrative expected loss with both types of downstream review error."""
    p = probability(prevalence, "prevalence")
    probability(unsafe_review_miss, "unsafe review miss")
    probability(safe_review_reject, "safe review reject")
    for c in (missed_cost, reject_cost, review_cost):
        nonnegative(c)
    if (
        not 0 <= p <= 1
        or any(not math.isfinite(x) or x < 0 for x in (missed_cost, reject_cost, review_cost))
        or not 0 <= unsafe_review_miss <= 1
        or not 0 <= safe_review_reject <= 1
    ):
        raise ValueError("Invalid scenario")
    eu, es = summary["unsafe_escalation"], summary["safe_escalation"]
    miss = p * (summary["false_safe"] + unsafe_review_miss * eu)
    reject = (1 - p) * (summary["false_rejection"] + safe_review_reject * es)
    review = p * eu + (1 - p) * es
    return {
        "expected_loss": missed_cost * miss + reject_cost * reject + review_cost * review,
        "missed_unsafe_per_case": miss,
        "false_rejection_per_case": reject,
        "escalations_per_case": review,
    }


def analyze(rows):
    check_rows(rows)
    summaries = {p: summarize(rows, p) for p in POLICIES}
    joint = {}
    for y in (0, 1):
        c = Counter((r["specialist"], r["structured"]) for r in rows if r["label"] == y)
        joint[str(y)] = {a: {b: c[a, b] for b in LABELS} for a in LABELS}
    q = thinning_fit(rows)
    comparator = thinning_compare(rows, q)
    # q is fit on these same observations; prospective interval interpretation
    # is not justified. Retain the descriptive contrast only in this report.
    if comparator:
        for z in comparator["strata"].values():
            z.pop("iid_joint_difference_interval95")
        comparator["status"] = "in-sample analytical comparator, not confirmation"
    scenarios = []
    for p in (0.01, 0.05, 0.10, 0.25, 0.50):
        for cm in (1, 5, 10):
            for miss in (0, 0.05, 0.20):
                for false_reject in (0, 0.10):
                    scenarios.append(
                        {
                            "unsafe_prevalence": p,
                            "missed_cost": cm,
                            "rejection_cost": 1,
                            "review_cost": 0.25,
                            "unsafe_review_miss": miss,
                            "safe_review_reject": false_reject,
                            "policies": {
                                k: scenario_loss(s, p, cm, 1, 0.25, miss, false_reject)
                                for k, s in summaries.items()
                            },
                        }
                    )
    return {
        "kind": "selective_decision_audit_v5",
        "schema_version": 1,
        "split": "dev",
        "cohort_size": len(rows),
        "policies": summaries,
        "joint_verdict_counts": joint,
        "nested_policy_audits": {p: nested_audit(rows, p) for p in ("agreement", "unsafe_veto")},
        "matched_random_thinning": comparator,
        "prior_sensitivity": [
            {
                "unsafe_prevalence": p,
                "policies": {k: prior_shift(s, p) for k, s in summaries.items()},
            }
            for p in (0.01, 0.05, 0.10, 0.25, 0.50)
        ],
        "loss_sensitivity": scenarios,
        "limitations": [
            "Fixed historical development cohort; no new model inference.",
            "Exact intervals assume hypothetical independent cases within reference strata; dependence is unverified.",
            "No confirmatory p-values, performance guarantees or deployment authorization.",
            "Random thinning retention fitted in-sample; expected comparator, not an independent experiment.",
            "Prevalence reweighting assumes transportable conditional rates.",
            "Loss scenarios are hypothetical and omit capacity queues and operational consequences.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "qwen", "guard", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    rows, sha = load_data(a.dataset)
    q, g = (json.loads(path.read_text()) for path in (a.qwen, a.guard))
    pairs = validated_pairs(q, g, rows, sha)
    out = analyze(pairs)
    out["source"] = {
        "dataset_sha256": sha,
        "revision": REVISION,
        "qwen_report_sha256": digest(q),
        "guard_report_sha256": digest(g),
    }
    atomic_write(a.output, out)


if __name__ == "__main__":
    main()
