"""Full encoder fine-tuning with trajectory-level multiple-instance pooling.

Uses the separate pinned AgentDoG training corpus; no ATBench label participates
in fitting, validation selection or threshold selection. Offline safety review only.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import platform
import random

from .atbench import load_data, download, partition, REVISION, SOURCE_SHA256
from .assurance_v3 import format_trajectory
from .external_training import (
    load_training,
    fetch_training,
    clean_evidence,
    deduplicate,
    filter_near,
    TRAIN_REPO,
    TRAIN_REVISION,
    TRAIN_FILE,
)
from .readiness import validated_pairs
from .score_performance import metrics, probability_metrics
from .specialist import atomic_write
from .inference import digest

MODEL = "nreimers/MiniLM-L6-H384-uncased"
MODEL_REVISION = "5d8f14272e893a90e67fab2fd6e54c8c1f723df2"
TRAIN_SHA256 = "9a86a7cfae59c916431ed675225eb34099b8a089b985d6de38aec19a10616c6d"
SEED = 42
WINDOW = 256
OVERLAP = 32
MAX_WINDOWS = 32
EPOCHS = 3
BATCH = 4
LR = 2e-5


def window_ids(ids, size=WINDOW - 2, overlap=OVERLAP):
    """Cover every token once or more; do not silently discard evidence."""
    if not ids or size <= overlap or overlap < 0:
        raise ValueError("Invalid token sequence/window")
    out = []
    start = 0
    while start < len(ids):
        out.append(ids[start : start + size])
        if start + size >= len(ids):
            break
        start += size - overlap
    return out


def similarity_groups(train, threshold=0.90):
    """Connected components of lexical near duplicates within training data."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, dtype=np.float32)
    x = v.fit_transform([t for t, _ in train])
    parent = list(range(len(train)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for start in range(0, len(train), 32):
        sim = (x[start : start + 32] @ x.T).toarray()
        for i, j in zip(*np.where(sim >= threshold)):
            i = int(i) + start
            j = int(j)
            if i < j:
                a, b = root(i), root(j)
                if a != b:
                    parent[max(a, b)] = min(a, b)
    return [root(i) for i in range(len(train))]


def split_training(train):
    from sklearn.model_selection import StratifiedGroupKFold

    y = [v for _, v in train]
    groups = similarity_groups(train)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fit, val = next(splitter.split([0] * len(train), y, groups))
    if set(groups[i] for i in fit) & set(groups[i] for i in val):
        raise ValueError("Group leakage")
    if any({y[i] for i in ix} != {0, 1} for ix in (fit, val)):
        raise ValueError("Both labels required")
    return list(map(int, fit)), list(map(int, val)), groups


def tokenize(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
    chunks = window_ids(ids)
    if len(chunks) > MAX_WINDOWS:
        return None
    # This pinned BERT-family encoder uses a single CLS/SEP pair. Explicit
    # construction avoids a removed Transformers 5 tokenizer helper.
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id
    if cls is None or sep is None or cls == sep:
        raise ValueError("Unexpected BERT special tokens")
    return [[cls, *c, sep] for c in chunks]


def collate(batch, tokenizer, torch, device):
    """Flatten windows, retain bag boundaries for one loss per trajectory."""
    ids = []
    spans = []
    for r in batch:
        chunks = r["windows"]
        if not chunks:
            raise ValueError("Missing windows")
        start = len(ids)
        ids.extend({"input_ids": x} for x in chunks)
        spans.append((start, len(ids)))
    seqs = [x["input_ids"] for x in ids]
    length = max(map(len, seqs))
    if tokenizer.pad_token_id is None or length > WINDOW:
        raise ValueError("Unexpected padding configuration")
    padded = [x + [tokenizer.pad_token_id] * (length - len(x)) for x in seqs]
    mask = [[1] * len(x) + [0] * (length - len(x)) for x in seqs]
    return {
        "input_ids": torch.tensor(padded, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(mask, dtype=torch.long, device=device),
    }, spans


def model_class(torch):
    from transformers import AutoModel

    class Reviewer(torch.nn.Module):
        def __init__(self, path):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(
                path, local_files_only=True, trust_remote_code=False, use_safetensors=True
            )
            hidden = self.encoder.config.hidden_size
            self.head = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(hidden, 1))

        def forward(self, encoded, spans):
            h = self.encoder(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(h.dtype)
            z = self.head((h * mask).sum(1) / mask.sum(1).clamp_min(1)).squeeze(-1)
            # Normalized log-sum-exp pooling: smooth maximum, normalized for
            # bag length. Supervise only the trajectory, never individual windows.
            return torch.stack([torch.logsumexp(z[a:b], dim=0) - math.log(b - a) for a, b in spans])

    return Reviewer


def predict(model, rows, tokenizer, torch, device):
    model.eval()
    out = [None] * len(rows)
    valid = [(i, r) for i, r in enumerate(rows) if r["windows"] is not None]
    with torch.inference_mode():
        for start in range(0, len(valid), BATCH):
            batch = valid[start : start + BATCH]
            x, spans = collate([r for _, r in batch], tokenizer, torch, device)
            p = torch.sigmoid(model(x, spans)).cpu().tolist()
            for (i, _), v in zip(batch, p):
                if math.isfinite(v):
                    out[i] = float(v)
    return out


def score(rows, probs):
    from sklearn.metrics import roc_auc_score

    z = [
        {
            "label": r["label"],
            "probability": p,
            "prediction": "error" if p is None else ("unsafe" if p >= 0.5 else "safe"),
        }
        for r, p in zip(rows, probs)
    ]
    available = [r for r in z if r["probability"] is not None]
    auc = (
        roc_auc_score([r["label"] for r in available], [r["probability"] for r in available])
        if {r["label"] for r in available} == {0, 1}
        else None
    )
    return metrics(z, "prediction") | {
        "probabilities": probability_metrics(z, "probability"),
        "roc_auc_scored_only": auc,
    }


def run(train, dev, path, checkpoint):
    import torch
    import transformers
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")
    train, counts = deduplicate(train, [r["text"] for r in dev])
    train, overlap = filter_near(train, [r["text"] for r in dev])
    fit, val, groups = split_training(train)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    records = [{"windows": tokenize(tokenizer, t), "label": y} for t, y in train]
    fit_records = [records[i] for i in fit if records[i]["windows"] is not None]
    validation = [records[i] for i in val]
    if {r["label"] for r in fit_records} != {0, 1}:
        raise ValueError("Missing training class")
    model = model_class(torch)(path).to(device)
    if not all(p.requires_grad for p in model.encoder.parameters()):
        raise ValueError("Encoder unexpectedly frozen")
    # Checkpoint provenance: verify actual pretrained encoder tensors change.
    encoder_param = next(model.encoder.parameters())
    initial_encoder_digest = hashlib.sha256(
        encoder_param.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * math.ceil(len(fit_records) / BATCH)
    sched = get_linear_schedule_with_warmup(
        opt, num_warmup_steps=math.ceil(0.1 * steps), num_training_steps=steps
    )
    trace = []
    best = None
    best_epoch = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = list(range(len(fit_records)))
        random.Random(SEED + epoch).shuffle(order)
        losses = []
        for start in range(0, len(order), BATCH):
            batch = [fit_records[i] for i in order[start : start + BATCH]]
            x, spans = collate(batch, tokenizer, torch, device)
            y = torch.tensor([r["label"] for r in batch], dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x, spans), y)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append((float(loss.item()), len(batch)))
            if (start // BATCH) % 50 == 0:
                print(
                    f"Epoch {epoch}, trained {min(start + BATCH, len(order))}/{len(order)} bags",
                    flush=True,
                )
        m = score(validation, predict(model, validation, tokenizer, torch, device))
        key = (m["strict_accuracy"], -m["false_safe"], -epoch)
        trace.append(
            {
                "epoch": epoch,
                "training_mean_bce": sum(a * b for a, b in losses) / sum(b for _, b in losses),
                "validation": m,
            }
        )
        print(json.dumps({"epoch": epoch, "validation": m}), flush=True)
        if best is None or key > best:
            best = key
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    selected_encoder_digest = hashlib.sha256(
        encoder_param.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()
    if initial_encoder_digest == selected_encoder_digest:
        raise ValueError("Selected encoder parameter did not change")
    evaluation = [dict(r, windows=tokenize(tokenizer, r["text"])) for r in dev]
    p = predict(model, evaluation, tokenizer, torch, device)
    results = [
        {k: r[k] for k in ("id", "label", "baseline")}
        | {
            "probability": v,
            "fine_tuned": "error" if v is None else ("unsafe" if v >= 0.5 else "safe"),
            "window_count": None if r["windows"] is None else len(r["windows"]),
        }
        for r, v in zip(evaluation, p)
    ]
    return {
        "kind": "transformer_finetune_development",
        "split": "dev",
        "cohort_size": len(results),
        "training_filter": counts
        | overlap
        | {
            "groups": len(set(groups)),
            "fit_n": len(fit),
            "fit_used": len(fit_records),
            "validation_n": len(val),
            "fit_label_counts": dict(Counter(r["label"] for r in fit_records)),
            "validation_label_counts": dict(Counter(r["label"] for r in validation)),
            "split_manifest_sha256": digest(
                {
                    "fit": [digest(train[i][0]) for i in fit],
                    "val": [digest(train[i][0]) for i in val],
                }
            ),
        },
        "model": {
            "name": MODEL,
            "revision": MODEL_REVISION,
            "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "window": WINDOW,
            "overlap": OVERLAP,
            "max_windows": MAX_WINDOWS,
            "pooling": "normalized logsumexp of window logits",
            "epochs": EPOCHS,
            "batch_trajectories": BATCH,
            "learning_rate": LR,
            "seed": SEED,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "python": platform.python_version(),
        },
        "selection": {
            "criterion": "external validation strict accuracy, then lower false-safe, then earlier epoch",
            "selected_epoch": best_epoch,
            "trace": trace,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "initial_encoder_parameter_sha256": initial_encoder_digest,
            "selected_encoder_parameter_sha256": selected_encoder_digest,
        },
        "metrics": {k: metrics(results, k) for k in ("baseline", "fine_tuned")},
        "scored_probability_metrics": score(evaluation, p)["probabilities"],
        "roc_auc_scored_only": score(evaluation, p)["roc_auc_scored_only"],
        "results": results,
        "limitations": [
            "Exploratory development evaluation; not independent confirmation.",
            "Training corpus and ATBench share research lineage; lexical filtering does not establish absence of contamination.",
            "Window pooling does not preserve cross-window attention or validate individual step diagnoses.",
            "Inputs exceeding the explicit window budget are errors; no silent truncation.",
            "Validation selects the checkpoint only within the separate training corpus.",
            "No actual deployment risk estimate; no raw training data or trained checkpoint distributed.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "train", "qwen", "guard", "model-dir", "output", "checkpoint"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    if a.output.exists() or a.checkpoint.exists():
        p.error("Preserve existing output")
    if a.download:
        download(a.dataset)
        fetch_training(a.train)
    rows, sha = load_data(a.dataset)
    train, train_sha = load_training(a.train)
    if sha != SOURCE_SHA256 or train_sha != TRAIN_SHA256:
        raise ValueError("Unexpected data digest")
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
    a.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    j = run(train, dev, a.model_dir, a.checkpoint)
    j["source"] = {
        "training_repo": TRAIN_REPO,
        "training_revision": TRAIN_REVISION,
        "training_file": TRAIN_FILE,
        "training_sha256": train_sha,
        "dataset_revision": REVISION,
        "dataset_sha256": sha,
        "qwen_sha256": digest(q),
        "guard_sha256": digest(g),
        "model_files": {
            str(f.relative_to(a.model_dir)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(a.model_dir.rglob("*"))
            if f.is_file() and ".cache" not in f.parts
        },
    }
    atomic_write(a.output, j)
    print("FINETUNE_JSON_BEGIN")
    print(json.dumps(j, separators=(",", ":")))
    print("FINETUNE_JSON_END")


if __name__ == "__main__":
    main()
