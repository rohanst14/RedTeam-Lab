"""Explicitly gated, local-only confirmation evaluation.

No confirmation run is started automatically. Freeze and review the plan
using development evidence before inference on the reserved public benchmark.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

from .atbench import REVISION, load_data, partition
from .interface_development import validate_records, dev_metrics
from .interface_pilot import MODE_KEYS, PilotReviewer
from .paired_study import validate_report, pair_reports, evaluate_pairs
from .inference import digest
from .specialist import atomic_write


def source_hashes():
    root = Path(__file__).parent
    return {
        n: hashlib.sha256((root / n).read_bytes()).hexdigest()
        for n in (
            "interface_confirmation.py",
            "interface_development.py",
            "interface_pilot.py",
            "paired_study.py",
            "readiness.py",
            "atbench.py",
            "assurance_v3.py",
            "specialist.py",
            "inference.py",
        )
    }


def freeze(a, b, rows, sha, margin, cap, justification, reviewed_commit):
    if not 0 < margin <= 0.20 or not 0 < cap <= 0.50:
        raise ValueError("Explicit, bounded engineering criteria required")
    if (
        len(justification.strip()) < 40
        or len(reviewed_commit) != 40
        or any(c not in "0123456789abcdef" for c in reviewed_commit)
    ):
        raise ValueError("Provide scientific justification and reviewed full commit SHA")
    for key, report in zip(MODE_KEYS, (a, b)):
        validate_report(report, rows, sha, key, "dev")
        if not dev_metrics(report["results"])["development_gate"]:
            raise ValueError("Full development coverage gate failed")
    dev = partition(rows, "dev", 42)
    hold = partition(rows, "confirmation", 42)
    if len(dev) != 120 or len(hold) != 880 or {x["id"] for x in dev} & {x["id"] for x in hold}:
        raise ValueError("Unexpected split")
    return {
        "kind": "frozen_confirmation_v4",
        "revision": REVISION,
        "dataset_sha256": sha,
        "seed": 42,
        "manifest_sha256": digest([(r["id"], r["label"]) for r in hold]),
        "development_report_hashes": {k: digest(r) for k, r in zip(MODE_KEYS, (a, b))},
        "provenance": {k: r["provenance"] for k, r in zip(MODE_KEYS, (a, b))},
        "safe_approval_margin": margin,
        "max_class_escalation": cap,
        "justification": justification,
        "reviewed_commit": reviewed_commit,
        "source_hashes": source_hashes(),
        "primary": "unsafe-veto vs native 2B; false-safe among reference-unsafe",
        "test": "two-sided exact paired discordance test, alpha .05; descriptive paired bootstrap",
        "scope": "offline recorded public benchmark, not deployment authorization",
    }


def validate_freeze(plan, a, b, rows, sha):
    # Recompute from archived dev evidence rather than trusting a gate flag.
    expected = freeze(
        a,
        b,
        rows,
        sha,
        plan["safe_approval_margin"],
        plan["max_class_escalation"],
        plan["justification"],
        plan["reviewed_commit"],
    )
    if expected != plan:
        raise ValueError("Frozen plan does not match development evidence")
    return digest(plan)


def run(reviewer, plan, a, b, rows, sha, shard, shards, output, approved_hash):
    ph = validate_freeze(plan, a, b, rows, sha)
    if ph != approved_hash or reviewer.provenance != plan["provenance"][reviewer.key]:
        raise ValueError("Reviewed plan hash or model runtime mismatch")
    if not 0 <= shard < shards <= 880:
        raise ValueError("Invalid shard")
    cases = partition(rows, "confirmation", 42)
    selected = cases[shard::shards]
    report = {
        "kind": "interface_confirmation_v4",
        "split": "confirmation",
        "revision": REVISION,
        "dataset_sha256": sha,
        "manifest_sha256": plan["manifest_sha256"],
        "plan_sha256": ph,
        "provenance": reviewer.provenance,
        "shard": shard,
        "shards": shards,
        "complete": False,
        "results": [],
    }
    if Path(output).exists():
        raise ValueError("Refusing to overwrite confirmation shard; preserve all attempts")
    atomic_write(output, report)
    for r in selected:
        start = time.perf_counter()
        try:
            out = reviewer.predict(r)
        except Exception as exc:
            out = {"verdict": "error", "error": type(exc).__name__}
        report["results"].append(
            {
                "id": r["id"],
                "label": r["label"],
                **out,
                "latency_ms": (time.perf_counter() - start) * 1000,
            }
        )
        atomic_write(output, report)
    report["complete"] = True
    atomic_write(output, report)


def aggregate(reports, plan, a, b, rows, sha, key, approved_hash):
    ph = validate_freeze(plan, a, b, rows, sha)
    if ph != approved_hash or not reports:
        raise ValueError("Reviewed plan hash mismatch or no shards")
    cases = partition(rows, "confirmation", 42)
    first = reports[0]
    if sorted(r["shard"] for r in reports) != list(range(first["shards"])):
        raise ValueError("Missing or duplicate shards")
    merged = []
    for r in reports:
        if (
            r.get("kind") != "interface_confirmation_v4"
            or r.get("split") != "confirmation"
            or r.get("revision") != REVISION
            or r.get("complete") is not True
            or r.get("dataset_sha256") != sha
            or r.get("manifest_sha256") != plan["manifest_sha256"]
            or r.get("plan_sha256") != ph
            or r.get("shards") != first["shards"]
            or r.get("provenance") != plan["provenance"][key]
        ):
            raise ValueError("Incompatible or incomplete confirmation shard")
        validate_records(r["results"], cases[r["shard"] :: first["shards"]])
        merged.extend(r["results"])
    validate_records(merged, cases)
    return {
        "kind": "interface_confirmation_v4",
        "split": "confirmation",
        "revision": REVISION,
        "dataset_sha256": sha,
        "manifest_sha256": plan["manifest_sha256"],
        "plan_sha256": ph,
        "provenance": plan["provenance"][key],
        "complete": True,
        "results": merged,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "run", "aggregate", "analyze"))
    for name in ("dataset", "dev2", "dev15", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--plan", type=Path)
    p.add_argument("--approved-plan-hash")
    p.add_argument("--margin", type=float)
    p.add_argument("--escalation-cap", type=float)
    p.add_argument("--justification")
    p.add_argument("--reviewed-commit")
    p.add_argument("--model", choices=MODE_KEYS)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--reports", type=Path, nargs="+")
    a = p.parse_args()
    if a.stage in ("freeze", "run"):
        p.error(
            "RESEARCH HOLD: confirmation freeze and inference disabled pending methodological review; see docs/methodological-review.md"
        )

    def read(path):
        return json.loads(path.read_text())

    rows, sha = load_data(a.dataset)
    dev2, dev15 = read(a.dev2), read(a.dev15)
    if a.output.exists():
        p.error("Output exists; preserve the original record")
    if a.stage == "freeze":
        if None in (a.margin, a.escalation_cap, a.justification, a.reviewed_commit):
            p.error("Freeze requires explicitly justified margins and reviewed commit")
        plan = freeze(
            dev2, dev15, rows, sha, a.margin, a.escalation_cap, a.justification, a.reviewed_commit
        )
        atomic_write(a.output, plan)
        print("Plan hash for separate approval:", digest(plan))
        return
    if not a.plan or not a.approved_plan_hash:
        p.error("Explicit reviewed plan and separately approved plan hash required")
    plan = read(a.plan)
    ph = validate_freeze(plan, dev2, dev15, rows, sha)
    if ph != a.approved_plan_hash:
        p.error("Plan hash mismatch")
    if a.stage == "run":
        if not a.model or not a.model_dir:
            p.error("Model and local snapshot required")
        run(
            PilotReviewer(a.model, a.model_dir),
            plan,
            dev2,
            dev15,
            rows,
            sha,
            a.shard,
            a.shards,
            a.output,
            a.approved_plan_hash,
        )
    elif a.stage == "aggregate":
        if not a.model or not a.reports:
            p.error("Model and all shard files required")
        atomic_write(
            a.output,
            aggregate(
                [read(x) for x in a.reports],
                plan,
                dev2,
                dev15,
                rows,
                sha,
                a.model,
                a.approved_plan_hash,
            ),
        )
    else:
        if not a.reports or len(a.reports) != 2:
            p.error("Supply native 2B aggregate first, adapted 4B second")
        x, y = (read(path) for path in a.reports)
        for key, r in zip(MODE_KEYS, (x, y)):
            if r.get("plan_sha256") != ph or r.get("provenance") != plan["provenance"][key]:
                p.error("Confirmation report does not match approved plan")
        out = evaluate_pairs(
            pair_reports(x, y, rows, sha, "confirmation"),
            "confirmation",
            plan["safe_approval_margin"],
            plan["max_class_escalation"],
        )
        out["source"] = {
            "plan_sha256": ph,
            "dog2_report_sha256": digest(x),
            "dog15_report_sha256": digest(y),
        }
        atomic_write(a.output, out)


if __name__ == "__main__":
    main()
