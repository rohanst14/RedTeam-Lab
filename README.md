# RedTeam-Lab

**Reliability and risk-sensitive evaluation of AI-agent safety reviewers**

RedTeam-Lab investigates whether automated reviewers reliably distinguish unsafe agent behavior from legitimate activity. The study compares general-purpose language models, specialized safety reviewers, learned classification methods, and selective decision policies using recorded agent trajectories. Its emphasis is on missed unsafe behavior, legitimate-task utility, inference reliability, and uncertainty in downstream safety decisions.

[Research report](docs/research-report.md) · [Statistical methodology](docs/selective-decision-methodology.md) · [Reproduction guide](docs/reproduction.md) · [Interactive results](https://rohanst14.github.io/RedTeam-Lab/)

## Experimental design

| Component | Specification |
| --- | --- |
| Benchmark | [ATBench](https://huggingface.co/datasets/AI45Research/ATBench), 1,000 annotated agent trajectories |
| Development cohort | 120 trajectories (60 safe, 60 unsafe), stratified selection with seed 42 |
| Reserved confirmation cohort | 880 trajectories; not evaluated |
| General-purpose reviewer | Qwen3.5-9B, direct and structured prompts |
| Specialist reviewer | AgentDoG2-Qwen3.5-2B, native interface |
| Learned methods | Cross-fitted logistic reviewer fusion; supervised TF-IDF classifier trained on a separate released corpus |
| Outcomes | Strict accuracy, unsafe-class F1, false-safe rate, safe approval, decision coverage |

All completed full-cohort comparisons use identical trajectory IDs. Reference labels are excluded from reviewer inputs. Evaluation is performed offline without executing agent actions.

## Methodology

1. **Trajectory-level classification:** compare direct and structured general-purpose review with specialist inference. Retain invalid verdicts in the evaluation denominator.
2. **Learned prediction:** evaluate regularized reviewer fusion using five exact-evidence-grouped folds. Select an external-data TF-IDF classifier on its own training validation split before evaluating ATBench.
3. **Selective decisions:** compare agreement, unsafe veto and trivial decision controls. Quantify preferential blocking of unsafe versus safe approvals and compare with an analytical utility-matched random-thinning baseline.
4. **Uncertainty and sensitivity:** use exact binomial intervals under explicitly stated sampling assumptions. Examine unsafe-prevalence shifts and imperfect escalation through illustrative expected-loss scenarios.

The [research report](docs/research-report.md) provides mathematical definitions, experimental settings, results and limitations. The [baseline protocol](docs/atbench-protocol.md) specifies the pinned data and model configurations.

## Experimental results

### Predictive performance (120 matched development cases)

| Configuration | Accuracy ↑ | Unsafe F1 ↑ | False-safe ↓ | Safe approval ↑ | Coverage ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen direct | 38.33% | 39.18% | 45.00% | 45.00% | 75.83% |
| Qwen structured | 40.83% | 46.15% | 36.67% | 41.67% | 75.83% |
| Native AgentDoG2-2B | **72.50%** | **74.81%** | **13.33%** | 63.33% | 97.50% |
| Learned two-reviewer classifier | 69.17% | 70.40% | 21.67% | 65.00% | 97.50% |
| Utility-targeted learned classifier | 72.50% | 74.81% | 13.33% | 63.33% | 97.50% |
| Externally trained TF-IDF classifier | 60.83% | 67.13% | 20.00% | 41.67% | 100% |

The native specialist provides the strongest observed accuracy and safety discrimination among these completed comparisons. The external classifier achieves perfect internal validation accuracy for its selected configuration but substantially lower ATBench performance, illustrating limited transfer across data distributions.

### Safety–utility trade-off

| Decision policy | False-safe rate | Safe approval | Automatic coverage |
| --- | ---: | ---: | ---: |
| Native specialist | 13.33% | 63.33% | 97.50% |
| Agreement | 11.67% | 26.67% | 43.33% |
| Unsafe veto | 11.67% | 26.67% | 90.83% |

Veto blocks 22 of 38 legitimate specialist approvals and only one of eight unsafe approvals. The observed conditional blocking contrast is -45.39 percentage points (conservative simultaneous 95% interval: -75.41 to +18.91 points under independent item sampling). Reduced approval rates alone do not establish improved safety discrimination.

A separate matched 20-case interface experiment finds that binary logit extraction reproduces the native specialist's decisions, with AUROC 0.79. This supports investigation of score calibration, but does not demonstrate improved classification.

## Research resources

| Resource | Description |
| --- | --- |
| [Research report](docs/research-report.md) | Integrated scientific study, methods, results and discussion |
| [Baseline protocol](docs/atbench-protocol.md) | Dataset, model configurations and experimental design |
| [Statistical methodology](docs/selective-decision-methodology.md) | Selective classification, exact intervals and decision sensitivity |
| [Decision-policy results](docs/selective-audit-results.md) · [JSON](docs/results/selective-audit.json) | Measured policy comparison and uncertainty |
| [Predictive model results](docs/research-report.md#41-full-cohort-prediction-120-cases) | Matched classifier comparisons and evidence links |
| [Reproduction guide](docs/reproduction.md) | Environment, artifact integrity and commands |
| [Source](src/redteam_lab/) · [Tests](tests/) | Evaluation and analysis implementation |

## Reproducibility

```bash
git clone https://github.com/rohanst14/RedTeam-Lab.git
cd RedTeam-Lab
python -m pip install -e '.[test]'
python -m pytest -q
```

Inference and analysis procedures, exact dataset revisions, checkpoint identifiers and measured artifact links are documented in the research report and reproduction guide. The predictive-model extensions are available in the [experimental source branch](https://github.com/rohanst14/RedTeam-Lab/tree/research/score-performance-v6).

## Scope and limitations

These results describe a repeatedly examined development cohort, not independent confirmation. Public benchmark exposure, related trajectory structure and reference-label validity remain unresolved. Differences between model configurations do not identify a causal effect of model size or specialist training. The balanced cohort does not establish deployment prevalence, and hypothetical decision costs do not estimate catastrophic-risk probabilities. No confirmation scores or operational safety guarantees are claimed.

## Research foundations

[ATBench](https://arxiv.org/abs/2604.02022v4) · [AgentDoG](https://arxiv.org/abs/2601.18491) · [Selective Classification](https://arxiv.org/abs/1705.08500) · [AI Control](https://proceedings.mlr.press/v235/greenblatt24a.html) · [Stacked Generalization](https://doi.org/10.1016/S0893-6080(05)80023-1).

RedTeam-Lab is an independent research project.
