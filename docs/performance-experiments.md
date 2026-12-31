# Predictive-model experiments

The completed release reconstructs all reported full-cohort methods on the same
120 development trajectories. Results and evidence links are in the
[research report](research-report.md) and [release summary](results/release-summary.json).

| Method | Measured object | Evidence |
|---|---|---|
| Learned reviewer fusion | Five-fold logistic heads fitted to frozen verdicts | [Report](../evidence/historical/16360810674/learned-fusion.json) |
| Binary score and calibration | Raw logits, fixed-grid affine transformation and utility thresholds | [Report](../evidence/historical/16363077329/performance.json) |
| Score and Qwen fusion | Grouped logistic heads using logits and structured verdicts | [Report](../evidence/historical/16363077329/score-fusion.json) |
| External TF-IDF | Sparse classifier selected on a separate training release | [Report](../evidence/historical/16360463051/external-comparison.json) |
| Binary AgentDoG-4B | Native binary checkpoint on matched cases | [Report](../evidence/historical/16370523609/binary-comparison.json) |
| MiniLM | Fine-tuned encoder with validation-based checkpoint selection | [Report](../evidence/historical/16378984442/transformer-comparison.json) |

The 20-case interface and score pilots remain separate exploratory records. They
are not pooled with the full-cohort observations or treated as additional independent
samples. The implemented five-fold grouping uses exact evidence hashes; all 120
development hashes are distinct, so it does not remove any near-duplicate task
relationships that may exist. Internal training validation and out-of-fold scoring
are distinct from confirmation on independently sourced data.

The current MiniLM configuration matches the completed report. An unverified
training extension from the experimental branch is excluded from the release results.

See [score methods](score-performance-methodology.md),
[encoder training](transformer-classification.md),
[archived environments](history/README.md) and the [methodological review](release-review.md).
