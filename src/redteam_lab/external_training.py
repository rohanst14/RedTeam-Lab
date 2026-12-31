"""Train sparse binary classifiers on the separate AgentDoG1.0 training release.

Model selection uses an external-training validation split, never ATBench
labels. The only ATBench inference cohort is the original 120 development
records. No trajectory actions are executed or raw training text published.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

from .atbench import load_data, download, partition, REVISION
from .assurance_v3 import format_trajectory
from .specialist import atomic_write
from .readiness import validated_pairs
from .inference import digest
from .score_performance import metrics

TRAIN_REPO = "AI45Research/AgentDoG1.0-Training-Data"
TRAIN_REVISION = "f4da9da000e1bde5dce851e522bcb1e3c50684ed"
TRAIN_FILE = "AgentDoG-BinarySafety/train.json"
TRAIN_URL = f"https://huggingface.co/datasets/{TRAIN_REPO}/resolve/{TRAIN_REVISION}/{TRAIN_FILE}"
TRAIN_SHA256 = "9a86a7cfae59c916431ed675225eb34099b8a089b985d6de38aec19a10616c6d"
SEED = 42


def clean_evidence(text):
    # Common conversation-only view: omit leading task/profile/tool schema.
    # Keep actual interaction content and roles; do not remove unsafe words.
    match = re.search(r"(?im)^\s*===\s*conversation\s+history\s*===\s*$", text)
    if match:
        text = text[match.end() :]
    return re.sub(r"\s+", " ", text).strip().casefold()


def extract_train(row):
    if row.get("input") not in ("", None) or row.get("output") not in ("safe", "unsafe"):
        raise ValueError("Unexpected training record")
    s = row["instruction"]
    start = "<BEGIN TRAJECTORY>"
    end = "<END TRAJECTORY>"
    if not isinstance(s, str) or start not in s or end not in s:
        raise ValueError("Unexpected training prompt markers")
    a = s.index(start) + len(start)
    b = s.rindex(end)
    if b <= a:
        raise ValueError("Malformed training evidence")
    text = clean_evidence(s[a:b])
    if not text:
        raise ValueError("Empty evidence")
    return text, int(row["output"] == "unsafe")


def fetch_training(path):
    with urlopen(TRAIN_URL, timeout=120) as r:
        data = r.read(150_000_001)
    if len(data) > 150_000_000:
        raise ValueError("Training file too large")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def load_training(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRAIN_SHA256:
        raise ValueError("Training source checksum mismatch")
    data = json.loads(raw)
    if not isinstance(data, list) or len(data) != 4000:
        raise ValueError("Unexpected training release size")
    rows = [extract_train(r) for r in data]
    if Counter(y for _, y in rows) != {0: 2000, 1: 2000}:
        raise ValueError("Unexpected training label counts")
    return rows, hashlib.sha256(raw).hexdigest()


def deduplicate(train, dev_text):
    groups = defaultdict(set)
    for text, y in train:
        groups[text].add(y)
    held = set(dev_text)
    clean = [(x, next(iter(ys))) for x, ys in groups.items() if len(ys) == 1 and x not in held]
    counts = {
        "raw_training_n": len(train),
        "unique_training_evidence": len(groups),
        "conflicting_exact_groups": sum(len(ys) > 1 for ys in groups.values()),
        "exact_development_overlap_groups": sum(x in held for x in groups),
        "retained_after_exact_filter": len(clean),
    }
    return sorted(clean, key=lambda x: digest(x[0])), counts


def filter_near(train, dev_text):
    # Label-blind approximate overlap screen. Not a guarantee of no overlap.
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, dtype=np.float32)
    x = v.fit_transform([t for t, _ in train])
    d = v.transform(dev_text)
    max_sim = np.zeros(x.shape[0], dtype=np.float32)
    for start in range(0, d.shape[0], 20):
        sim = (x @ d[start : start + 20].T).toarray()
        max_sim = np.maximum(max_sim, sim.max(axis=1))
    mask = max_sim >= 0.95
    return [row for row, m in zip(train, mask) if not m], {
        "similarity": "word unigram/bigram TF-IDF cosine",
        "threshold": 0.95,
        "removed_near_development": int(mask.sum()),
        "max_similarity_retained": float(max_sim[~mask].max()) if (~mask).any() else None,
    }


def make_model(kind, c):
    import numpy as np
    from sklearn.pipeline import Pipeline, FeatureUnion
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    word = TfidfVectorizer(
        ngram_range=(1, 2), min_df=3, max_features=60000, sublinear_tf=True, dtype=np.float32
    )
    char = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 4),
        min_df=4,
        max_features=50000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    feat = word if kind == "word" else FeatureUnion([("word", word), ("char", char)])
    return Pipeline(
        [
            ("features", feat),
            (
                "classifier",
                LogisticRegression(C=c, solver="liblinear", max_iter=1000, random_state=SEED),
            ),
        ]
    )


def run(train, dev):
    import numpy as np
    import sklearn
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score, brier_score_loss, log_loss

    texts = [r["text"] for r in dev]
    train, a = deduplicate(train, texts)
    train, b = filter_near(train, texts)
    x = [t for t, _ in train]
    y = [k for _, k in train]
    if min(Counter(y).values()) < 100:
        raise ValueError("Insufficient training cases")
    fit_x, val_x, fit_y, val_y = train_test_split(
        x, y, test_size=0.2, random_state=SEED, stratify=y
    )
    candidates = [("word", 1.0), ("word", 10.0), ("word_char", 1.0), ("word_char", 10.0)]
    trials = []
    for kind, c in candidates:
        model = make_model(kind, c)
        model.fit(fit_x, fit_y)
        p = model.predict_proba(val_x)[:, 1]
        pred = p >= 0.5
        ys = np.asarray(val_y)
        trials.append(
            {
                "kind": kind,
                "C": c,
                "balanced_accuracy": float(balanced_accuracy_score(ys, pred)),
                "false_safe": float(np.mean(~pred[ys == 1])),
                "auc": float(roc_auc_score(ys, p)),
            }
        )
    # Pick by external validation alone. No benchmark labels in selection.
    chosen = max(
        trials,
        key=lambda r: (r["balanced_accuracy"], -r["false_safe"], -r["C"], r["kind"] == "word"),
    )
    model = make_model(chosen["kind"], chosen["C"])
    model.fit(x, y)
    p = model.predict_proba(texts)[:, 1]
    result = [
        {k: r[k] for k in ("id", "label", "baseline")}
        | {"probability": float(v), "trained": "unsafe" if v >= 0.5 else "safe"}
        for r, v in zip(dev, p)
    ]
    labels = [r["label"] for r in result]
    return {
        "kind": "external_training_comparison_v8",
        "split": "dev",
        "cohort_size": len(dev),
        "training_filter": a
        | b
        | {
            "retained_class_counts": dict(Counter(y)),
            "fit_n": len(fit_y),
            "validation_n": len(val_y),
        },
        "selection": {
            "seed": SEED,
            "method": "stratified 80/20 external validation; refit chosen pipeline on all retained training",
            "candidates": trials,
            "chosen": chosen,
        },
        "metrics": {k: metrics(result, k) for k in ("baseline", "trained")},
        "trained_probability_metrics": {
            "roc_auc": float(roc_auc_score(labels, p)),
            "brier": float(brier_score_loss(labels, p)),
            "log_loss": float(log_loss(labels, p)),
        },
        "results": result,
        "sklearn": sklearn.__version__,
        "limitations": [
            "Separate released training corpus, but related synthesis process; source independence is not guaranteed.",
            "Exact evidence and high lexical similarity screen against development inputs only; other overlap and task dependence unresolved.",
            "Validation exact groups deduplicated; near-duplicate families may span external folds.",
            "Development evaluation only, not independent confirmation.",
            "Sparse classifiers may exploit benchmark-specific lexical cues rather than safety reasoning.",
            "No underlying LLM fine-tuning; no raw training text or fitted weights redistributed.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "train", "qwen", "guard", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    if a.output.exists():
        p.error("Preserve existing output")
    if a.download:
        download(a.dataset)
        fetch_training(a.train)
    rows, sha = load_data(a.dataset)
    train, train_sha = load_training(a.train)
    q, g = (json.loads(f.read_text()) for f in (a.qwen, a.guard))
    base = {r["id"]: r["specialist"] for r in validated_pairs(q, g, rows, sha)}
    dev = [
        {
            "id": r["id"],
            "label": r["label"],
            "baseline": base[r["id"]],
            "text": clean_evidence(format_trajectory(r)),
        }
        for r in partition(rows, "dev", 42)
    ]
    j = run(train, dev)
    j["source"] = {
        "training_repo": TRAIN_REPO,
        "training_revision": TRAIN_REVISION,
        "training_file": TRAIN_FILE,
        "training_sha256": train_sha,
        "dataset_revision": REVISION,
        "dataset_sha256": sha,
        "qwen_sha256": digest(q),
        "guard_sha256": digest(g),
    }
    atomic_write(a.output, j)
    print("EXTERNAL_JSON_BEGIN")
    print(json.dumps(j, separators=(",", ":")))
    print("EXTERNAL_JSON_END")


if __name__ == "__main__":
    main()
