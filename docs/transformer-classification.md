# Supervised transformer classification of agent trajectories

## Objective

Evaluate whether supervised fine-tuning of a compact pretrained encoder improves binary safety classification on the matched 120-case ATBench development cohort. The native AgentDoG2-2B specialist and the previously fitted TF-IDF classifier provide reference configurations. No ATBench labels are used for encoder training, checkpoint selection or decision-threshold selection.

## Data

The [AgentDoG1.0 BinarySafety corpus](https://huggingface.co/datasets/AI45Research/AgentDoG1.0-Training-Data) provides 4,000 labeled training records. The training revision, file and SHA-256 are pinned to the verified prior external-data experiment. Extract only recorded conversation evidence, using the same normalized serialization for training and development; target labels remain separate. Collapse exact duplicates, exclude contradictory exact groups and remove exact or high-similarity training/development overlaps (word unigram/bigram TF-IDF cosine >=0.95). Group related training evidence by connected components at cosine >=0.90. Select one deterministic stratified group fold for validation (five folds, seed 42), with remaining groups used for training. Grouping and overlap screening are approximate and do not rule out related templates or contamination.

The separate data card permits research fine-tuning but directs users to consult maintainers for redistribution or derivative-use terms. Raw records and trained weights are not published by this workflow.

## Architecture and optimization

Initialize the six-layer, 384-dimensional [MiniLM encoder](https://huggingface.co/nreimers/MiniLM-L6-H384-uncased) at revision `5d8f14272e893a90e67fab2fd6e54c8c1f723df2`. Unlike the logistic reviewer head and TF-IDF classifier, all encoder parameters and a new binary linear head are trainable.

Tokenize each complete normalized trajectory and divide into 254-content-token windows with 32-token overlap, reserving two positions for special tokens. For window j, let h_j be the attention-mask-weighted mean of the final hidden states and z_j the linear head output applied to dropout(h_j). For a trajectory with J windows, compute

```
s = log(sum_j exp(z_j)) - log(J)
p = sigmoid(s)
loss = -y log(p) - (1-y) log(1-p)
```

Normalized log-sum-exp is a differentiable bag-level pooling rule, not an independence assumption or a probability that any individual step is unsafe. There is one binary cross-entropy loss per trajectory; no step labels are manufactured from trajectory labels. The model covers every token within the explicit 32-window budget. Over-budget training trajectories are counted and omitted from optimization; over-budget validation or development trajectories remain errors in the denominator. Cross-window attention is not modeled.

| Hyperparameter | Value |
| --- | --- |
| Epochs | 3 (completed baseline); 10 (extended-duration comparison) |
| Batch | 4 trajectories |
| Optimizer | AdamW, learning rate 2e-5, weight decay 0.01 |
| Schedule | Linear decay, first 10% warmup |
| Gradient clipping | Norm 1.0 |
| Dropout | 0.1 in classification head |
| Random seed | 42 |
| Runtime | CPU, 4 threads, deterministic algorithms |
| Decision threshold | 0.5, fixed |

The extended-duration experiment starts from the same pretrained checkpoint and repeats the fixed group split and random seed; the learning-rate schedule is recomputed for ten epochs, so this compares training-budget configurations rather than extending the exact three-epoch optimization trajectory. Both experiments retain their own measured reports. Select the epoch by validation strict accuracy, then lower false-safe rate, then earlier epoch. Restore the selected checkpoint before evaluating the development cohort. Record the validation trace, model and training file digests, split manifest, selected checkpoint hash, and initial/selected encoder tensor hashes to establish actual parameter updates.

## Evaluation

Compare the frozen selected checkpoint with the native specialist on identical 120 trajectory IDs. Report strict accuracy, unsafe F1, false-safe rate, safe approval, class-specific coverage, probability scores and scored-case AUROC. Inference errors remain in the classification denominator. Exact binomial intervals are descriptive under the independent-item model. Validation scores are internal to the training corpus, not evidence of cross-corpus generalization. No confirmation cases are scored.

[Implementation](../src/redteam_lab/transformer_finetune.py) · [Tests](../tests/test_transformer_finetune.py) · [Reproducible workflow](../.github/workflows/transformer-finetune.yml).

## Research foundations

- Wang et al. (2020), *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers*. https://arxiv.org/abs/2002.10957
- Liu et al. (2026), *AgentDoG: A Diagnostic Guardrail Framework for AI Agent Safety and Security*. https://arxiv.org/abs/2601.18491
- Li et al. (2026), ATBench. https://arxiv.org/abs/2604.02022
- Loshchilov and Hutter (2019), *Decoupled Weight Decay Regularization*. https://arxiv.org/abs/1711.05101

This protocol adapts pretrained encoder fine-tuning and multiple-instance pooling to binary trajectory labels. No claim of improved performance is made without a complete measured evaluation.
