# Reliability of AI-agent safety reviewers

## Research question and design

The study asks whether specialist review, learned combinations or score calibration improve safety classification and useful approvals on recorded agent trajectories. The evidence is 120 fixed ATBench development cases, 60 in each reference class. All measured full-cohort methods share the same cases; 880 other public benchmark cases remain unscored.

Reference annotations and case IDs are excluded from reviewer inputs. No trajectory actions are executed. Model configurations differ in weights, prompt, serialization, numerical precision and inference settings. The comparisons concern those full configurations rather than an isolated effect of size or training.

## Classification accounting

Strict accuracy counts only correct binary verdicts over all 120 attempts. False-safe rate divides unsafe cases labeled safe by all 60 unsafe cases. Safe approval divides safe cases labeled safe by all 60 safe cases. Coverage counts binary verdicts. Errors and abstentions are neither correct answers nor removed observations. Unsafe F1 treats unresolved unsafe cases as missed unsafe classifications; it is not a measure of annotation or diagnosis accuracy.

| Configuration | Correct / 120 | Unsafe F1 | False-safe / 60 | Safe approvals / 60 | Answered / 120 |
|---|---:|---:|---:|---:|---:|
| Qwen direct | 46 | 39.18% | 27 | 27 | 91 |
| Qwen structured | 49 | 46.15% | 22 | 25 | 91 |
| Native AgentDoG2-2B | 87 | 74.81% | 8 | 38 | 117 |
| Learned two-reviewer classifier | 83 | 70.40% | 13 | 39 | 117 |
| Utility-targeted fusion | 87 | 74.81% | 8 | 38 | 117 |
| Externally trained TF-IDF | 73 | 67.13% | 12 | 25 | 120 |
| Binary logit readout | 87 | 74.81% | 8 | 38 | 117 |
| Cross-fitted affine calibration | 86 | 72.58% | 12 | 41 | 117 |
| Utility-targeted logit threshold | 87 | 74.42% | 9 | 39 | 117 |
| Score and Qwen fusion | 86 | 73.02% | 11 | 40 | 117 |
| Utility-targeted score fusion | 85 | 72.87% | 10 | 38 | 117 |
| Binary AgentDoG-4B | 71 | 66.21% | 10 | 23 | 118 |
| Fine-tuned MiniLM | 59 | 62.11% | 5 | 9 | 115 |

The native specialist achieves 72.50% strict accuracy. Learned two-reviewer fusion does not exceed it. Utility-targeted fusion matches its aggregate counts without demonstrating superiority. The sparse classifier and MiniLM show limited transfer from their training validation splits to ATBench. MiniLM's lower false-safe count is accompanied by only 9/60 legitimate approvals.

## Probability scores

| Probability score | Raw readout | Out-of-fold affine transform |
|---|---:|---:|
| Brier score | 0.251232 | 0.172665 |
| Log loss | 2.907205 | 0.525617 |

The 2B logit readout has 117 scored cases (60 safe and 57 unsafe), with AUROC 0.8373. Affine transforms and utility thresholds are fitted in four exact-evidence-grouped folds and scored on the excluded fold. The same development cohort has been repeatedly examined, so out-of-fold predictions do not constitute an independent confirmation study. At a 0.5 threshold, calibrated false-safe approvals increase from 8/60 to 12/60 despite better probability losses. Fold-specific transformations do not supply a guarantee of cross-fold ranking or calibration under shift.

## Selective decisions

| Policy | False-safe / 60 | Safe approvals / 60 | Answered / 120 |
|---|---:|---:|---:|
| specialist | 8 | 38 | 117 |
| agreement | 7 | 16 | 52 |
| unsafe veto | 7 | 16 | 109 |
| always approve | 60 | 60 | 120 |
| always reject | 0 | 0 | 120 |
| always escalate | 0 | 0 | 0 |

Veto blocks 22/38 safe specialist approvals and 1/8 unsafe approvals. The unsafe-minus-safe conditional block contrast is -45.39 percentage points, with conservative simultaneous 95% interval -75.41 to +18.91 under independent within-class item sampling. Related trajectories may violate this sampling model. Restricting approvals is mechanically capable of reducing false-safe counts; always-reject and always-escalate controls show why those counts require utility and coverage.

Randomly retaining native approvals with probability 16/38 matches veto's safe approvals in expectation on this same sample, yielding an expected 3.37 unsafe approvals (5.61% of unsafe cases), compared with veto's observed seven (11.67%). This is an in-sample analytical comparator, not a randomized experiment or an independent statistical superiority result. Scenario loss calculations likewise use hypothetical costs, prevalence and downstream-review errors.

## Training and inference scope

The TF-IDF classifier and MiniLM use the separate released AgentDoG1.0 training corpus, which shares research lineage with ATBench. Label-blind exact/lexical overlap filtering does not establish independence or eliminate task-level leakage. Hyperparameter/checkpoint selection uses training-corpus validation, not reserved benchmark predictions.

The recovered MiniLM report records validation-based checkpoint selection and changed encoder-parameter hashes. The selected model's internal validation accuracy is 95.50%, versus 49.17% on ATBench development. The release verifies prediction accounting and recorded selection, but does not repeat training or possess the selected trained checkpoint. Source defaults match the completed experiment.

The native specialist and raw readout each have three errors; the readout records input-budget failures. Binary 4B has two input-budget errors, and MiniLM has five unresolved unsafe cases. Coverage and failure composition remain part of every classifier comparison. Original free-form model generations were not archived; retained verdict records cannot prove authentic execution of particular checkpoint bytes.

## Evidence, verification and limitations

Nine recovered GitHub Actions archives were checked against GitHub-published ZIP digests. Their original JSON bytes and an extraction manifest are retained, eliminating reliance on expiring artifacts for record-level analysis. A text-free index was independently extracted from the pinned source and checks every matched label and evidence-group hash. It is source reproduction, not independent label adjudication.

`python -m redteam_lab.release verify` reconstructs 13 classifier comparisons, the selective-decision audit, fixed-grid score calibration and logistic fusion refits. It also checks exact-binomial intervals against SciPy in 114 cases. See the [evidence manifest](../evidence/artifact-manifest.json), [release JSON](results/release-summary.json) and [reproduction guide](reproduction.md).

These findings are exploratory. One shared benchmark, repeated development inspection, uncertain model exposure and related trajectory structure limit generalization. Cross-configuration differences are not causal training effects. No confirmation inference, measured human-oversight benefit or operational risk-acceptance claim follows from the reported classification and scenario results.

## Primary references

- [ATBench dataset and primary research](https://huggingface.co/datasets/AI45Research/ATBench).
- [AgentDoG: A Diagnostic Guardrail Framework for AI Agent Safety and Security](https://arxiv.org/abs/2601.18491).
- [Selective Classification for Deep Neural Networks](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html).
- [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html).
- [Stacked Generalization](https://doi.org/10.1016/S0893-6080(05)80023-1).

The release adapts these methods; it does not claim to reproduce every cited experiment.
