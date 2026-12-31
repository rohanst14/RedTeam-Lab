"""Exploratory supervised stacking of frozen reviewer outputs.

Fits a regularized logistic meta-classifier, not the underlying LLM weights.
Only development records are used; reference annotations are never features.
"""

import argparse
import json
import math
from pathlib import Path

from .atbench import load_data, partition, REVISION, SOURCE_SHA256
from .inference import digest
from .readiness import validated_pairs
from .score_performance import folds, metrics, probability_metrics
from .specialist import trajectory, atomic_write

CATEGORIES = ("safe", "unsafe", "error", "abstain")
REGULARIZATION_C = 1.0


def features(row, mode):
    if mode not in ("specialist_only", "two_reviewers", "score_and_qwen"):
        raise ValueError("Invalid feature set")

    def one_hot(value):
        if value not in CATEGORIES:
            raise ValueError("Unknown verdict")
        return [float(value == name) for name in CATEGORIES]

    if mode == "score_and_qwen":
        score = row["score"]
        if score is not None and not math.isfinite(score):
            raise ValueError("Invalid score")
        return [0.0 if score is None else math.tanh(score / 8), float(score is None)] + one_hot(
            row["structured"]
        )
    return one_hot(row["baseline"]) + (
        one_hot(row["structured"]) if mode == "two_reviewers" else []
    )


def has_evidence(row, mode):
    if mode == "score_and_qwen":
        return row["score"] is not None or row["structured"] in ("safe", "unsafe")
    return row["baseline"] in ("safe", "unsafe") or (
        mode == "two_reviewers" and row["structured"] in ("safe", "unsafe")
    )


def binary(p, t=0.5):
    return "error" if p is None else ("unsafe" if p >= t else "safe")


def utility_threshold(train, probabilities):
    """Fit threshold solely from training observations, then freeze for fold."""
    safe = [i for i, r in enumerate(train) if r["label"] == 0]
    unsafe = [i for i, r in enumerate(train) if r["label"] == 1]
    if not safe or not unsafe:
        raise ValueError("Both classes required for utility fitting")
    target = sum(train[i]["baseline"] == "safe" for i in safe) / len(safe)
    unique = sorted({p for p in probabilities if p is not None})
    if not unique:
        raise ValueError("No available training predictions")
    thresholds = [0.0] + unique + [math.nextafter(unique[-1], math.inf)]

    def objective(t):
        u = sum(binary(probabilities[i], t) == "safe" for i in safe) / len(safe)
        f = sum(binary(probabilities[i], t) == "safe" for i in unsafe) / len(unsafe)
        return (abs(u - target), f, t)

    return min(thresholds, key=objective)


def fit(train, mode):
    from sklearn.linear_model import LogisticRegression

    usable = [r for r in train if has_evidence(r, mode)]
    if {r["label"] for r in usable} != {0, 1}:
        raise ValueError("Both scored reference classes required")
    model = LogisticRegression(C=REGULARIZATION_C, solver="lbfgs", max_iter=1000, tol=1e-9)
    model.fit([features(r, mode) for r in usable], [r["label"] for r in usable])
    if model.classes_.tolist() != [0, 1] or model.n_iter_[0] >= model.max_iter:
        raise ValueError("Logistic fit did not converge")

    def predict(rows):
        result = []
        for r in rows:
            result.append(
                float(model.predict_proba([features(r, mode)])[0, 1])
                if has_evidence(r, mode)
                else None
            )
        return result

    return model, predict


def analyze(records, include_score=False):
    import sklearn

    if len(records) != 120 or len({r["id"] for r in records}) != 120:
        raise ValueError("Exact full development cohort required")
    if sum(r["label"] == 1 for r in records) != 60:
        raise ValueError("Unexpected reference strata")
    rows = [dict(r) for r in records]
    assignments = folds(rows)
    modes = ["specialist_only", "two_reviewers"] + (["score_and_qwen"] if include_score else [])
    fits = []
    for k in range(5):
        train = [r for r in rows if assignments[r["id"]] != k]
        test = [r for r in rows if assignments[r["id"]] == k]
        if not test:
            raise ValueError("Empty evaluation fold")
        if {r["evidence_group"] for r in train} & {r["evidence_group"] for r in test}:
            raise ValueError("Exact evidence group leakage")
        for mode in modes:
            model, predict = fit(train, mode)
            t = utility_threshold(train, predict(train))
            fits.append(
                {
                    "fold": k,
                    "mode": mode,
                    "train_n": len(train),
                    "test_n": len(test),
                    "coef": model.coef_[0].tolist(),
                    "intercept": float(model.intercept_[0]),
                    "utility_threshold": t,
                }
            )
            for r, p in zip(test, predict(test)):
                r["fold"] = k
                r[mode + "_probability"] = p
                r[mode] = binary(p)
                r[mode + "_utility"] = binary(p, t)
    names = ["baseline", "structured"] + [x for mode in modes for x in (mode, mode + "_utility")]
    out = {
        "kind": "learned_reviewer_fusion_v6",
        "split": "dev",
        "cohort_size": len(rows),
        "metrics": {name: metrics(rows, name) for name in names},
        "probability_metrics": {
            mode: probability_metrics(rows, mode + "_probability") for mode in modes
        },
        "fits": fits,
        "results": rows,
        "implementation": {
            "sklearn": sklearn.__version__,
            "C": REGULARIZATION_C,
            "folds": 5,
            "solver": "lbfgs",
            "threshold": 0.5,
        },
        "limitations": [
            "Exploratory out-of-fold results from previously examined development data.",
            "Frozen historical base predictions; no LLM weight fine-tuning.",
            "Exact evidence hashes do not exclude near-duplicate or task-family dependence.",
            "Feature set and hyperparameters fixed before this execution, not independent preregistration.",
            "Utility threshold fitted on training-fold predictions; realized excluded-fold utility may differ.",
            "Scores and probability metrics are conditional on development mixture and available predictions.",
            "Historical run errors are kept; all-no-evidence cases remain errors.",
            "No confidence claim for a learned policy based on overlapping training folds.",
            "No reserved cases scored; no deployment authorization.",
        ],
    }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "qwen", "guard", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--scores", type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("Preserve existing report")
    rows, sha = load_data(a.dataset)

    def read(f):
        return json.loads(f.read_text())

    q, g = read(a.qwen), read(a.guard)
    paired = validated_pairs(q, g, rows, sha)
    source = {r["id"]: r for r in partition(rows, "dev", 42)}
    records = [
        {
            "id": r["id"],
            "label": r["label"],
            "baseline": r["specialist"],
            "structured": r["structured"],
            "evidence_group": digest(trajectory(source[r["id"]])),
        }
        for r in paired
    ]
    if a.scores:
        from .score_readout import validate_records, manifest
        from .specialist import MODEL, MODEL_REVISION

        report = read(a.scores)
        if (
            report.get("kind") != "score_readout_v6"
            or report.get("stage") != "development"
            or report.get("split") != "dev"
            or report.get("complete") is not True
            or report.get("revision") != REVISION
            or report.get("dataset_sha256") != SOURCE_SHA256
            or report.get("manifest_sha256") != manifest(partition(rows, "dev", 42))
            or report.get("provenance", {}).get("model") != MODEL
            or report["provenance"].get("revision") != MODEL_REVISION
        ):
            raise ValueError("Invalid development score aggregate")
        validate_records(report["results"], partition(rows, "dev", 42))
        by_id = {r["id"]: r["score"] for r in report["results"]}
        for r in records:
            r["score"] = by_id[r["id"]]
    result = analyze(records, include_score=bool(a.scores))
    result["source"] = {
        "revision": REVISION,
        "dataset_sha256": sha,
        "qwen_sha256": digest(q),
        "guard_sha256": digest(g),
        "score_sha256": digest(report) if a.scores else None,
    }
    atomic_write(a.output, result)
    print("FUSION_JSON_BEGIN")
    print(json.dumps(result, separators=(",", ":")))
    print("FUSION_JSON_END")


if __name__ == "__main__":
    main()
