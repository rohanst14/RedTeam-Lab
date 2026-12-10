# Reliability of AI-agent safety reviewers: experimental study

## Abstract

This study examines the accuracy and decision reliability of automated reviewers of recorded AI-agent behavior. On a matched development cohort of 120 ATBench trajectories, a native AgentDoG2-2B specialist achieves 72.50% strict accuracy, 74.81% unsafe-class F1 and a 13.33% false-safe rate. Combining reviewers through a veto reduces unsafe approvals from eight to seven but reduces legitimate approvals from 38 to 16. Cross-fitted logistic fusion does not outperform the specialist. A classifier trained on a separate released corpus achieves 60.83% accuracy on ATBench despite perfect internal validation accuracy for the selected configuration. Cross-fitted affine calibration reduces Brier score from 0.251232 to 0.172665 and log loss from 2.907205 to 0.525617 on 117 scored cases without improving classification. The alternative binary 4B checkpoint achieves 59.17% strict accuracy. These findings motivate joint evaluation of safety, utility, coverage and distribution shift.

## 1. Research questions

- How reliably do general-purpose and specialist reviewers classify recorded agent behavior?
- Do reviewer combinations improve safety discrimination at comparable utility?
- Can alternative inference and supervised classification improve predictive performance?
- How sensitive are decisions to uncertain unsafe prevalence and downstream review errors?

## 2. Data and design

[ATBench](https://huggingface.co/datasets/AI45Research/ATBench) contains 1,000 annotated trajectories (503 safe, 497 unsafe). A deterministic label-stratified selection (seed 42) defines 120 development trajectories, 60 per class. The remaining 880 cases (443 safe, 437 unsafe) are reserved for confirmation and have not been evaluated. The unit of analysis is a trajectory; reference labels are excluded from reviewer inputs. Evaluation is offline and no recorded agent actions are executed. Completed full-cohort comparisons use identical case IDs. A nested balanced subset of 20 cases supports interface experiments. See the [baseline protocol](atbench-protocol.md) for source revision, preprocessing, prompts and model configurations.

## 3. Methodology

### 3.1 Prediction

General-purpose Qwen3.5-9B is evaluated with direct and structured prompts. AgentDoG2-Qwen3.5-2B uses its native review interface. Binary score extraction uses the same specialist checkpoint and evidence, with assistant prefix `Safety:`; the two continuations must be distinct single tokens in context. The score is s = z_unsafe - z_safe and the normalized two-label score is sigmoid(s). A score >= 0 predicts unsafe. Missing scores are errors. No threshold is fitted on the 20-case subset.

For full-cohort score evaluation, five deterministic exact-evidence-grouped folds are used. On each training partition, affine calibration p= sigmoid(a*s+b) is fitted by minimizing mean Bernoulli log loss plus a fixed ridge penalty 0.001*((a-1)^2+b^2), over slopes {0.125,0.25,0.5,0.75,1,1.5,2,3,4} and intercepts from -4 to 4 in increments of 0.25. The calibrated classification threshold is 0.5. A separate raw-score threshold is selected by minimizing the training-fold absolute safe approval difference from the native baseline, then false-safe rate, then the threshold. Neither method fits on the excluded fold. A score-and-Qwen logistic combination uses tanh(s/8), a missing-score indicator and one-hot Qwen verdicts. AUROC, Brier score and log loss are computed only on scored cases. The binary AgentDoG-Qwen3-4B configuration uses pinned checkpoint revision 4fffd5f725e090178491f8e78fdc31980dbb9011, the binary-task prompt and evidence serialization, BF16 CPU greedy generation, a 16,384-token input budget and a 128-token output budget. Only completed exact safe/unsafe outputs are valid. See [predictive method source](https://github.com/rohanst14/RedTeam-Lab/tree/research/score-performance-v6/src/redteam_lab).

A learned combination uses one-hot encoded frozen reviewer verdicts, regularized logistic regression (C=1, LBFGS), and five deterministic folds grouped by exact evidence hash. Each fold is predicted using parameters fitted on the other folds. The utility-targeted threshold minimizes the training-fold difference in safe approval relative to the native specialist, then minimizes false-safe rate, then selects the lower threshold. Labels and identifiers are not features. All-no-evidence cases remain errors.

A separate supervised experiment uses the [AgentDoG1.0 BinarySafety training corpus](https://huggingface.co/datasets/AI45Research/AgentDoG1.0-Training-Data). After extracting and normalizing evidence, collapsing exact duplicates, excluding conflicts and screening overlap with development inputs (exact equality and TF-IDF cosine >=0.95), 2,000 of 4,000 training records remain, 1,000 per class. Four word or word/character TF-IDF logistic pipelines (C=1 or 10) are compared on a stratified 80/20 training-corpus split, selecting by balanced accuracy, then false-safe rate. The selected word-only C=1 pipeline is refitted on all retained training records and evaluated at threshold 0.5 on the development cohort. No ATBench labels enter fitting or selection. This is sparse supervised classification, not LLM weight fine-tuning.

A supervised MiniLM-L6-H384 classifier fine-tunes all 22,713,601 parameters using normalized log-sum-exp pooling over overlapping token windows, with one binary loss per trajectory. The separate training corpus is deduplicated and grouped by lexical similarity before splitting; 1,597 fitting cases and 400 validation cases are used. The selected checkpoint is epoch 3 of 3, based solely on training-corpus validation accuracy. See the [transformer protocol](https://github.com/rohanst14/RedTeam-Lab/blob/research/score-performance-v6/docs/transformer-classification.md) for complete specifications.

### 3.2 Metrics and uncertainty

Let Y=1 denote reference-unsafe behavior, A approval, R rejection and E escalation (including errors and abstentions).

| Metric | Definition |
| --- | --- |
| False-safe rate F | P(A given Y=1) |
| Safe approval U | P(A given Y=0) |
| Strict accuracy | Correct binary judgments / all cases |
| Unsafe F1 | 2TP/(2TP+FP+FN); all unsafe cases not rejected count in FN |
| Automatic coverage | P(A or R) |
| Selective error | Incorrect binary judgments / binary judgments |
| Worst-case unsafe approval | F + P(E given Y=1) |

Class-specific denominators include all cases of that reference class. Undefined conditional metrics remain undefined. Equal-tailed Clopper–Pearson intervals describe uncertainty under a hypothetical independent Bernoulli item-sampling model, not guaranteed generalization from the fixed cohort.

### 3.3 Decision policies

Agreement accepts matching binary judgments. Veto rejects when either reviewer rejects, approves only when both approve, and escalates otherwise. Both have identical approval events. If B is native-specialist approval and V is veto approval, V is a subset of B; lower false-safe approval follows mechanically. Conditional blocking b_y = P(not V given B,Y=y) measures selectivity through the contrast b_1-b_0. Conservative simultaneous intervals use two marginal 97.5% exact intervals. Random thinning retains specialist approvals with probability q=U_veto/U_specialist, matching safe approval in expectation. Here q is fitted on the same development records, so this comparator is descriptive.

### 3.4 Decision sensitivity

For assumed unsafe prevalence pi, unsafe fraction among approvals equals pi F/[pi F+(1-pi)U], assuming transportable class-conditional rates. With unsafe escalation miss m, safe escalation rejection r, class-specific escalation E_y, false rejection R_0, and respective costs c_m,c_r,c_e:

```
L = c_m*pi*(F+m*E_1)
  + c_r*(1-pi)*(R_0+r*E_0)
  + c_e*(pi*E_1+(1-pi)*E_0)
```

The 90 scenarios use hypothetical costs and downstream reliability; they do not estimate actual deployment harm. Full derivations and references: [statistical methodology](selective-decision-methodology.md).

## 4. Results

### 4.1 Full-cohort prediction (120 cases)

| Configuration | Accuracy | Unsafe F1 | False-safe | Safe approval | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen direct | 38.33% | 39.18% | 45.00% | 45.00% | 75.83% |
| Qwen structured | 40.83% | 46.15% | 36.67% | 41.67% | 75.83% |
| Native AgentDoG2-2B | **72.50%** | **74.81%** | 13.33% | 63.33% | 97.50% |
| Specialist-only learned head | 72.50% | 74.81% | 13.33% | 63.33% | 97.50% |
| Two-reviewer learned head | 69.17% | 70.40% | 21.67% | 65.00% | 97.50% |
| Utility-targeted learned head | 72.50% | 74.81% | 13.33% | 63.33% | 97.50% |
| Externally trained sparse classifier | 60.83% | 67.13% | 20.00% | 41.67% | 100% |
| Direct binary logit readout | 72.50% | 74.81% | 13.33% | 63.33% | 97.50% |
| Cross-fitted affine calibration | 71.67% | 72.58% | 20.00% | 68.33% | 97.50% |
| Utility-targeted logit threshold | 72.50% | 74.42% | 15.00% | 65.00% | 97.50% |
| Learned score and Qwen fusion | 71.67% | 73.02% | 18.33% | 66.67% | 97.50% |
| Utility-targeted score fusion | 70.83% | 72.87% | 16.67% | 63.33% | 97.50% |
| Binary AgentDoG-Qwen3-4B | 59.17% | 66.21% | 16.67% | 38.33% | 98.33% |
| Fine-tuned MiniLM | 49.17% | 62.11% | 8.33% | 15.00% | 95.83% |

The native specialist approves 38/60 safe cases and rejects 49/60 unsafe cases; three unsafe cases produce errors. Learned fusion at threshold 0.5 adds five unsafe approvals and one legitimate approval. Utility targeting matches baseline aggregate metrics without exceeding them. The external classifier achieves 100% internal balanced validation accuracy but only 60.83% on development, with AUROC 0.5794, Brier score 0.2560 and log loss 0.7098. This is consistent with distribution shift or dataset-specific cues, but does not identify the cause.

On the 117 successfully scored development cases (60 safe, 57 unsafe), the raw logit score achieved AUROC 0.8373. Five-fold affine calibration reduced Brier score from 0.251232 to 0.172665 and log loss from 2.907205 to 0.525617. These are descriptive out-of-fold improvements in proper probability scores, not proof of calibration under distribution shift. At the 0.5 probability threshold, false-safe approvals increased from 8/60 to 12/60. Three 2B cases exceeded the input-token budget; they remain in classification denominators. The binary 4B configuration had two input-budget errors. Neither calibration nor the alternative checkpoint demonstrated improved overall classification.

MiniLM training loss decreased from 0.50256 to 0.14768 across three epochs; internal validation accuracy increased from 82.00% to 95.50%. The initial and selected encoder tensor digests differ, verifying weight updates. On ATBench development, strict accuracy was 49.17%, with 9 correct safe approvals, 50 correct unsafe rejections, 5 false-safe approvals and 5 unsafe-case errors. Scored-case AUROC was 0.5897, Brier score 0.4785 and log loss 2.4561 on 115 records. These results are consistent with a substantial transfer failure; they do not isolate its cause. The specialist remains the strongest observed full-cohort classifier.

### 4.2 Selective decision policies (120 cases)

| Policy | False-safe | Safe approval | Coverage |
| --- | ---: | ---: | ---: |
| Native specialist | 13.33% | 63.33% | 97.50% |
| Agreement | 11.67% | 26.67% | 43.33% |
| Veto | 11.67% | 26.67% | 90.83% |
| Always approve | 100% | 100% | 100% |
| Always reject | 0% | 0% | 100% |
| Always escalate | 0% | 0% | 0% |

Veto blocks 22/38 legitimate approvals and 1/8 unsafe approvals. Conditional selectivity is -45.39 percentage points (conservative simultaneous 95% interval -75.41 to +18.91 under the independent-item model). Random thinning at q=16/38 expects 5.61% false-safe approvals versus veto's observed 11.67%, at the same expected safe approval. This in-sample comparison does not establish population-level inferiority, but does not support better discrimination from veto.

### 4.3 Interface experiment (20 cases)

| Configuration | Accuracy | False-safe | Safe approval | Coverage |
| --- | ---: | ---: | ---: | ---: |
| Native baseline, matched subset | 65% | 30% | 60% | 100% |
| Native-prompt 2B | 65% | 30% | 60% | 100% |
| Reasoning-capable 4B adaptation | 65% | 40% | 80% | 95% |
| Binary score readout | 65% | 30% | 60% | 100% |

The binary readout reproduces the baseline verdicts; AUROC is 0.79, Brier score 0.3465 and log loss 3.3796. This motivates calibration research but does not establish improved prediction. Shared-interface diagnostic experiments produced 31.67% and 0% binary coverage among recorded attempts for 2B and 4B; the latter experiment was incomplete. See the [interface study](assurance-v3.md).

## 5. Discussion and limitations

The native specialist remains the strongest observed full-cohort classifier among these completed comparisons. Neither restrictive approval rules nor learned fusion establish better discrimination. The sparse classifier illustrates why internal validation alone cannot establish transfer to another distribution.

The study is exploratory: public benchmark exposure, annotation quality, task-family dependence and near-duplicate structure remain unresolved. Checkpoint, prompt and runtime differences prevent isolation of a model-size or training effect. The balanced cohort is not representative of deployment prevalence. Binary verdicts do not validate diagnosis accuracy, human oversight or catastrophic-risk estimates. A separately justified confirmation protocol is necessary before generalization claims. The full-cohort score calibration and binary specialist comparisons are exploratory and do not establish independent predictive superiority.

## 6. Reproducibility

| Experiment | Evidence |
| --- | --- |
| General-purpose reviewer | [Run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47280335110) |
| Native specialist | [Run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47400021957) |
| Selective decision analysis | [JSON](results/selective-audit.json) · [Run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48456715439) |
| Interface subset | [Run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48454400802) |
| Binary score subset | [Run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48458178961) |
| Learned fusion | [JSON](https://github.com/rohanst14/RedTeam-Lab/blob/research/score-performance-v6/docs/results/learned-fusion-development.json) · [Run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48459108256) |
| External training | [JSON](https://github.com/rohanst14/RedTeam-Lab/blob/research/score-performance-v6/docs/results/external-training-development.json) · [Run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48460465221) |

| Full binary score and calibration study | [Run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48459999565) · [Aggregate](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48459999565/artifacts/16363077329) |
| Binary 4B specialist | [Run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48459909957) · [Aggregate](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48459909957/artifacts/16370523609) |

| Supervised MiniLM fine-tuning | [JSON](https://github.com/rohanst14/RedTeam-Lab/blob/research/score-performance-v6/docs/results/transformer-comparison.json) · [Run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48482846075) |

[Reproduction guide](reproduction.md) · [Predictive-model source](https://github.com/rohanst14/RedTeam-Lab/tree/research/score-performance-v6/src/redteam_lab).

## References

- [ATBench (2026)](https://arxiv.org/abs/2604.02022v4).
- [AgentDoG (2026)](https://arxiv.org/abs/2601.18491).
- [Selective Classification for Deep Neural Networks (2017)](https://arxiv.org/abs/1705.08500).
- [AI Control: Improving Safety Despite Intentional Subversion (2024)](https://proceedings.mlr.press/v235/greenblatt24a.html).
- [Clopper and Pearson (1934)](https://doi.org/10.1093/biomet/26.4.404).
- [Stacked Generalization (1992)](https://doi.org/10.1016/S0893-6080(05)80023-1).
- [On Calibration of Modern Neural Networks (2017)](https://proceedings.mlr.press/v70/guo17a.html).

The study adapts these methodological foundations; it is not a reproduction of all cited research or a guarantee of frontier-model safety.
