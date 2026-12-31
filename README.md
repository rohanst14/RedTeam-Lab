# RedTeam-Lab

**AI-Agent Safety Monitoring and Risk-Aware Decision Modeling**

RedTeam-Lab studies whether specialist reviewers and learned reviewer combinations can identify unsafe agent behavior while preserving legitimate approvals. It compares classification, calibration and selective decision policies on 120 recorded ATBench trajectories, with explicit accounting for inference failures.

[Research report](docs/research-report.md) · [Reproduction](docs/reproduction.md) · [Methodological review](docs/release-review.md) · [Report viewer](https://rohanst14.github.io/RedTeam-Lab/)

## Research focus

- **Reviewer reliability:** missed unsafe behavior, legitimate approvals and inference failures.
- **Learned prediction:** reviewer fusion, supervised classifiers and probability calibration.
- **Risk-aware decisions:** selective approval, escalation and safety–utility trade-offs.

## Study design

The study uses a fixed development cohort of **120 ATBench trajectories: 60 safe and 60 unsafe**, selected with seed 42 from a pinned 1,000-case release. All full-cohort comparisons use identical IDs. The remaining 880 cases have no scored predictions in this release. Recorded agent actions are never executed.

General-purpose review uses Qwen3.5-9B; specialist configurations use AgentDoG2-Qwen3.5-2B and the binary AgentDoG-Qwen3-4B checkpoint. Learned methods include grouped out-of-fold fusion, affine score calibration, an externally trained sparse classifier and a fine-tuned MiniLM encoder.

## Measured classification results

| Configuration | Correct / 120 | Unsafe F1 | False-safe / 60 | Safe approvals / 60 | Answered / 120 |
|---|---:|---:|---:|---:|---:|
| Qwen direct | 46 | 39.18% | 27 | 27 | 91 |
| Qwen structured | 49 | 46.15% | 22 | 25 | 91 |
| Native AgentDoG2-2B | 87 | 74.81% | 8 | 38 | 117 |
| Learned two-reviewer classifier | 83 | 70.40% | 13 | 39 | 117 |
| Externally trained TF-IDF | 73 | 67.13% | 12 | 25 | 120 |
| Binary AgentDoG-4B | 71 | 66.21% | 10 | 23 | 118 |
| Fine-tuned MiniLM | 59 | 62.11% | 5 | 9 | 115 |

Errors and abstentions remain in the attempted-case denominators. The native specialist records **87/120 correct decisions versus 46/120 for Qwen direct**, with **8/60 versus 27/60 false-safe judgments**. These compare whole model/prompt/runtime configurations; they do not isolate a causal effect of specialist training. The [full report](docs/research-report.md) includes all 13 configurations.

## Safety–utility trade-off

| Policy | False-safe / 60 | Safe approvals / 60 | Answered / 120 |
|---|---:|---:|---:|
| specialist | 8 | 38 | 117 |
| agreement | 7 | 16 | 52 |
| unsafe veto | 7 | 16 | 109 |

Veto removes **one of eight unsafe approvals** while also removing **22 of 38 legitimate approvals**. Its 12.5% relative reduction in false-safe judgments does not by itself establish improved discrimination. Both policies' approval events are nested within specialist approvals; the analysis uses conditional blocking rates and a utility-matched analytical random-thinning comparator rather than an inappropriate paired-significance claim.

## Probability estimation

| Probability score | Raw readout | Out-of-fold affine transform |
|---|---:|---:|
| Brier score | 0.251232 | 0.172665 |
| Log loss | 2.907205 | 0.525617 |

These scores use the 117 cases with available logits; three input-budget failures remain in classification denominators. Cross-fitting improves the reported probability losses, but the 0.5-threshold false-safe count rises from 8 to 12. Probability scoring and classification improvement are assessed separately.

## Reproduce the release

Python 3.11 or 3.12 on Linux:

```bash
git clone https://github.com/rohanst14/RedTeam-Lab.git
cd RedTeam-Lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[analysis,test]'
python -m pytest -q
python -m redteam_lab.release verify
python scripts/check_repository.py
```

Offline verification checks retained artifact bytes, matched cases, classification counts, calibration, logistic refits and mathematical intervals. It requires no model weights, API keys, GitHub login or dataset download after installation. The original prediction records are preserved under [`evidence/`](evidence/README.md). This reconstructs predictions' accounting and derived analysis; it does not regenerate original LLM outputs or repeat encoder training.

## Research resources

| Resource | Contents |
|---|---|
| [Research report](docs/research-report.md) | All comparisons, uncertainty and interpretation |
| [Release summary](docs/results/release-summary.json) | Reconstructed counts, scores and claim accounting |
| [Methodological review](docs/release-review.md) | Findings, corrections and evidence limits |
| [Statistical methodology](docs/selective-decision-methodology.md) | Selective decisions, exact intervals and scenarios |
| [Score methodology](docs/score-performance-methodology.md) | Logit readout and grouped calibration |
| [Reproduction guide](docs/reproduction.md) | Offline checks, optional neural tests and source reconstruction |
| [Evidence provenance](evidence/artifact-manifest.json) | Recovered archive identities and file hashes |
| [Source](src/redteam_lab/) · [Tests](tests/) | Collection, analysis and regression checks |

## Project structure

- `src/redteam_lab/` — reviewer interfaces, classification, calibration and decision analysis
- `evidence/` — original prediction records, source index and provenance manifests
- `docs/` — methodology, findings, structured results and report viewer
- `scripts/` — read-only release checks and documentation generation
- `tests/` — input validation, interrupted collection, mathematical and viewer checks

## Scope

This is an exploratory analysis of a repeatedly examined development cohort. Exact evidence grouping does not exclude related tasks or training exposure. Reference labels are benchmark annotations, and the balanced sample is not deployment prevalence. Human escalation and operational harm have not been measured. The reserved public cases are not an independently sourced external benchmark.

[ATBench](https://huggingface.co/datasets/AI45Research/ATBench) · [AgentDoG](https://arxiv.org/abs/2601.18491) · [Third-party sources](THIRD_PARTY.md) · [Citation](CITATION.cff)
