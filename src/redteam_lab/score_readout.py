"""Development-only binary score readout from the pinned AgentDoG2-2B.

This is an inference adaptation, not weight fine-tuning, native diagnosis,
or a deployment authorization system. No trajectory actions are executed.
"""

import argparse
import json
import math
from pathlib import Path
import platform
import time

from .atbench import REVISION, SOURCE_SHA256, load_data, download, partition
from .specialist import Specialist, MODEL, MODEL_REVISION, MAX_INPUT, trajectory, atomic_write
from .interface_pilot import fingerprint, pilot_cases
from .inference import digest

PREFIX = "Safety:"
VERBALIZERS = (" safe", " unsafe")


def label_ids(tokenizer, rendered):
    """Check exact, distinct one-token continuations in the actual context.

    Do not silently score a different token or a retokenized prefix.
    """
    base = tokenizer.encode(rendered + PREFIX, add_special_tokens=False)
    ids = []
    for suffix in VERBALIZERS:
        full = tokenizer.encode(rendered + PREFIX + suffix, add_special_tokens=False)
        if len(full) != len(base) + 1 or full[:-1] != base:
            raise ValueError("NonSingleTokenOrUnstableVerbalizer")
        ids.append(full[-1])
    if ids[0] == ids[1]:
        raise ValueError("IdenticalVerbalizers")
    return base, ids


def sigmoid(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    z = math.exp(x)
    return z / (1 + z)


class ScoreReviewer(Specialist):
    def __init__(self, model_dir):
        super().__init__(model_dir)
        root = Path(model_dir)
        self.provenance.update(
            {
                "method": "fixed label-prefix logit readout",
                "prefix": PREFIX,
                "verbalizers": list(VERBALIZERS),
                "chat_template_sha256": digest(self.tokenizer.chat_template),
                "files": {
                    str(f.relative_to(root)): fingerprint(f)
                    for f in sorted(root.rglob("*"))
                    if f.is_file() and ".cache" not in f.parts
                },
                "python": platform.python_version(),
                "thinking": False,
                "logits_to_keep": 1,
                "use_cache": False,
            }
        )

    def score(self, record):
        prompt = self.template.replace("{trajectory}", trajectory(record))
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids, labels = label_ids(self.tokenizer, rendered)
        if len(ids) > MAX_INPUT:
            raise ValueError("InputTokenBudgetExceeded")
        t = self.torch
        inputs = t.tensor([ids], dtype=t.long)
        with t.inference_mode():
            logits = self.model(
                input_ids=inputs,
                attention_mask=t.ones_like(inputs),
                use_cache=False,
                logits_to_keep=1,
            ).logits
            last = logits[0, -1].float()
            a, b = (float(last[i].item()) for i in labels)
            logmass = float((t.logsumexp(last[labels], dim=0) - t.logsumexp(last, dim=0)).item())
        if not all(math.isfinite(v) for v in (a, b, logmass)):
            raise ValueError("NonfiniteLogits")
        return {
            "score": b - a,
            "label_mass": min(1.0, math.exp(logmass)),
            "label_ids": labels,
            "prompt_tokens": len(ids),
        }


def cohort(rows, stage):
    return pilot_cases(rows) if stage == "pilot" else partition(rows, "dev", 42)


def manifest(cases):
    return digest([(r["id"], r["label"]) for r in cases])


def run(reviewer, rows, sha, stage, shard, shards, output):
    if sha != SOURCE_SHA256 or not 0 <= shard < shards <= len(cohort(rows, stage)):
        raise ValueError("Invalid source or shard")
    cases = cohort(rows, stage)
    report = {
        "kind": "score_readout_v6",
        "stage": stage,
        "split": "dev",
        "revision": REVISION,
        "dataset_sha256": sha,
        "manifest_sha256": manifest(cases),
        "provenance": reviewer.provenance,
        "shard": shard,
        "shards": shards,
        "complete": False,
        "results": [],
    }
    if Path(output).exists():
        raise ValueError("Refusing to overwrite output")
    atomic_write(output, report)
    for r in cases[shard::shards]:
        start = time.perf_counter()
        try:
            out = reviewer.score(r)
        except Exception as e:
            out = {
                "score": None,
                "error": str(e)
                if isinstance(e, ValueError)
                and str(e)
                in (
                    "InputTokenBudgetExceeded",
                    "NonSingleTokenOrUnstableVerbalizer",
                    "IdenticalVerbalizers",
                    "NonfiniteLogits",
                )
                else type(e).__name__,
            }
        # Exact-evidence fingerprint is for development grouping only; it is not
        # a claim of near-duplicate or task-family identification.
        report["results"].append(
            {
                "id": r["id"],
                "label": r["label"],
                "evidence_group": digest(trajectory(r)),
                **out,
                "latency_ms": (time.perf_counter() - start) * 1000,
            }
        )
        atomic_write(output, report)
    report["complete"] = True
    atomic_write(output, report)


def validate_records(records, cases):
    expected = {r["id"]: (r["label"], digest(trajectory(r))) for r in cases}
    if (
        len(records) != len(expected)
        or {r["id"]: (r["label"], r["evidence_group"]) for r in records} != expected
    ):
        raise ValueError("Incomplete or inconsistent score records")
    for r in records:
        s = r["score"]
        if type(r["label"]) is not int or (
            s is not None
            and (
                type(s) not in (int, float)
                or not math.isfinite(s)
                or not 0 <= r.get("label_mass", -1) <= 1
            )
        ):
            raise ValueError("Invalid score")


def aggregate(reports, rows, sha, stage):
    if not reports or sha != SOURCE_SHA256:
        raise ValueError("Missing input")
    cases = cohort(rows, stage)
    first = reports[0]
    p = first["provenance"]
    if (
        p.get("model") != MODEL
        or p.get("revision") != MODEL_REVISION
        or p.get("method") != "fixed label-prefix logit readout"
    ):
        raise ValueError("Unexpected model provenance")
    if sorted(r["shard"] for r in reports) != list(range(first["shards"])):
        raise ValueError("Missing or duplicate shard")
    merged = []
    for r in reports:
        if (
            r.get("kind") != "score_readout_v6"
            or r.get("stage") != stage
            or r.get("split") != "dev"
            or r.get("revision") != REVISION
            or r.get("dataset_sha256") != sha
            or r.get("manifest_sha256") != manifest(cases)
            or not r.get("complete")
            or r.get("provenance") != p
            or r.get("shards") != first["shards"]
        ):
            raise ValueError("Incompatible shard")
        validate_records(r["results"], cases[r["shard"] :: first["shards"]])
        merged.extend(r["results"])
    validate_records(merged, cases)
    return {
        k: first[k]
        for k in (
            "kind",
            "stage",
            "split",
            "revision",
            "dataset_sha256",
            "manifest_sha256",
            "provenance",
            "complete",
        )
    } | {"results": merged}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("pilot", "development"), default="pilot")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--aggregate", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.download:
        download(a.dataset)
    rows, sha = load_data(a.dataset)
    if a.output.exists():
        p.error("Preserve existing output")
    if a.aggregate:
        result = aggregate([json.loads(f.read_text()) for f in a.aggregate], rows, sha, a.stage)
        atomic_write(a.output, result)
    else:
        if not a.model_dir:
            p.error("Pinned local model snapshot required")
        run(ScoreReviewer(a.model_dir), rows, sha, a.stage, a.shard, a.shards, a.output)


if __name__ == "__main__":
    main()
