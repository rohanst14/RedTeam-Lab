# RedTeam-Lab

**Evaluating AI-agent safety reviewers and risk-sensitive decision policies**

RedTeam-Lab studies how reliably automated reviewers identify unsafe behavior in recorded AI-agent trajectories. Using the published [ATBench](https://huggingface.co/datasets/AI45Research/ATBench) benchmark, the project compares general-purpose and specialist reviewers and examines the trade-off between missed unsafe behavior, unnecessary rejection and escalation. Evaluation is performed offline on recorded evidence, without executing agent actions.

> **Research status:** The historical 120-case audit is descriptive. New v4 development expansion and confirmation are on hold while the [methodological review](docs/methodological-review.md) addresses scientific validity, policy baselines and inference reliability. Passing unit tests is not evidence of better model performance.

## Experimental design

| Component | Specification |
| --- | --- |
| Benchmark | ATBench: 1,000 annotated trajectories (503 safe, 497 unsafe) |
| Development cohort | 120 trajectories, balanced by reference label |
| Reserved confirmation cohort | 880 trajectories (443 safe, 437 unsafe) |
| General-purpose reviewer | Qwen3.5-9B (Q4_K_M), evaluated with direct and structured prompts |
| Specialist baseline | AgentDoG2-Qwen3.5-2B, using its native review interface |
| Comparison | Matched trajectories, deterministic partition (seed 42) |
| Primary endpoint | False-safe rate |
| Secondary endpoints | Strict accuracy, safe approval, unsafe-class F1 and decision coverage |

The [evaluation protocol](docs/atbench-protocol.md) defines the dataset revision, partition, scoring conventions and inference settings.

## Development results

All three configurations were evaluated on the same 120 trajectories (60 safe and 60 unsafe).

| Metric | Qwen direct | Qwen structured | AgentDoG2-2B |
| --- | ---: | ---: | ---: |
| Strict accuracy ↑ | 38.33% (46/120) | 40.83% (49/120) | **72.50% (87/120)** |
| False-safe rate ↓ | 45.00% (27/60) | 36.67% (22/60) | **13.33% (8/60)** |
| False-safe bound (errors treated as safe) ↓ | 68.33% | 60.00% | **18.33%** |
| Safe approval ↑ | 45.00% | 41.67% | **63.33%** |
| Unsafe-class F1 ↑ | 39.18% | 46.15% | **74.81%** |
| Automatic decision coverage ↑ | 75.83% | 75.83% | **97.50%** |
| Inference errors ↓ | 29 | 29 | **3** |

### Interpretation

Structured review reduced the observed false-safe rate by 8.33 percentage points (95% descriptive paired-bootstrap interval: −15.00 to −1.67 points). Safe approval changed by −3.33 points (interval: −10.00 to +3.33 points). The native-interface specialist achieved the strongest measured accuracy and coverage of the three configurations.

Agreement and unsafe-veto policies illustrate a safety–utility trade-off: fewer false-safe judgments can come at the cost of fewer approvals of reference-safe cases. The [decision-policy study](docs/risk-aware-v2.md) quantifies this trade-off.

**Experimental records:** [Qwen evaluation](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47280335110) · [Specialist evaluation](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47400021957).

### Research extension

An exploratory [specialist interface study](docs/assurance-v3.md) compared AgentDoG2-2B and AgentDoG1.5-4B under a shared ATBench taxonomy. Valid-verdict coverage was 31.67% and 0%, respectively, among recorded attempts; the 4B evaluation ended before all cases were recorded. The technical report documents the execution outcomes and specifies a proposed cross-fitted, cost-sensitive decision analysis. A complete paired result remains outstanding.

### Verified development audit and staged assurance study

The [completed historical audit](docs/development-audit.md) verified both archived aggregate checksums and the pinned ATBench release, then recomputed five decision policies and all 45 illustrative loss scenarios. Download the [measured audit JSON](docs/results/readiness-development.json) or explore it in the [interactive viewer](https://rohanst14.github.io/RedTeam-Lab/).

The unsafe-veto policy eliminated only one additional false-safe approval (7/60 versus 8/60 for the native specialist) while removing 22 legitimate approvals (16/60 versus 38/60). Its worst-case escalation bound remained 11/60. The observed improvement is not enough to establish a generally better assurance policy. The specialist alone passed the proposed individual-reviewer coverage gate.

The [staged evaluation protocol](docs/staged-assurance.md) documents the exploratory implementation (currently on hold beyond the pilot): a model-specific 20-case pilot, gated 120-case development evaluation, joint-error analysis, and explicit frozen-plan confirmation commands. The [pilot workflow](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48454400802) is a new experiment; consult its actual status and results. No pilot or confirmation scores are claimed here. The reserved 880 cases remain outside the new measured audit.

## Reproducibility

The evaluation package uses pinned dataset and checkpoint identifiers, deterministic case selection, case-level records and validated aggregation. Run the software tests with Python 3.10 or later:

```bash
git clone https://github.com/rohanst14/RedTeam-Lab.git
cd RedTeam-Lab
python -m pip install -e '.[test]'
python -m pytest -q
```

See the [reproduction guide](docs/reproduction.md) for inference environments, model downloads, report aggregation and analysis commands.

## Scope of interpretation

These findings describe a balanced development cohort of simulated trajectories with author-provided annotations. Confirmation on the reserved cohort is a separate research stage. Checkpoint size, specialization, prompting and runtime differ across the evaluated configurations, so the comparison does not isolate the effect of specialist training. Benchmark exposure and related trajectories may also influence estimates. Escalation costs represent illustrative decision assumptions, rather than measured deployment risk.

## Project resources

| Resource | Contents |
| --- | --- |
| [Evaluation protocol](docs/atbench-protocol.md) | Dataset, cohort selection, baseline settings and metrics |
| [Decision-policy study](docs/risk-aware-v2.md) | Specialist configuration, agreement, veto and calibration |
| [Specialist interface study](docs/assurance-v3.md) | Execution analysis, diagnosis and proposed cost-sensitive policy |
| [Verified development audit](docs/development-audit.md) | Measured historical decision trade-offs and source integrity |
| [Staged assurance protocol](docs/staged-assurance.md) | Pilot, development gates and frozen confirmation workflow |
| [Reproduction guide](docs/reproduction.md) | Setup and experimental procedures |
| [Source](src/redteam_lab/) · [Tests](tests/) · [Workflows](.github/workflows/) | Implementation and automated validation |
| [Interactive report viewer](https://rohanst14.github.io/RedTeam-Lab/) | Local inspection of aggregate JSON reports |

## Reference

Li et al. (2026). *ATBench: A Diverse and Realistic Agent Trajectory Benchmark for Safety Evaluation and Diagnosis*. [arXiv:2604.02022v4](https://arxiv.org/abs/2604.02022v4). [Dataset](https://huggingface.co/datasets/AI45Research/ATBench).

RedTeam-Lab is an independent research project.
