# Development performance experiments (V4–V8)

**Research status:** development-stage model selection, not independent confirmation. The previously verified native AgentDoG2-2B remains the strongest supported full-cohort baseline until a better complete matched evaluation exists. The 880 reserved ATBench cases remain unevaluated.

## Completed V4 and V6 pilots

The [V4 interface pilot](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48454400802) and [V6 binary-score pilot](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48458178961) evaluated the same deterministic 20 development cases (10 reference-safe, 10 reference-unsafe). Their complete archives were downloaded and checked against the GitHub-published SHA-256 digests:

- [V4 aggregate](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48454400802/artifacts/16360393544): `888bee6f35d4751665807a777b324571e175881c06a191021336ecc3ebb6b051`.
- [V6 aggregate](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48458178961/artifacts/16360513010): `9ce1c0c9248076dad35542aed1bcf7f83a39318ae1559eb5d454a4aa7589d6db`.

| Configuration | Strict accuracy | False-safe | Safe approval | Binary coverage |
| --- | ---: | ---: | ---: | ---: |
| Historical native 2B, matched subset | 13/20 (65%) | 3/10 (30%) | 6/10 (60%) | 20/20 (100%) |
| V4 native-prompt 2B | 13/20 (65%) | 3/10 (30%) | 6/10 (60%) | 20/20 (100%) |
| V4 4B native-format adaptation | 13/20 (65%) | 4/10 (40%) | 8/10 (80%) | 19/20 (95%) |
| V6 fixed binary score readout | 13/20 (65%) | 3/10 (30%) | 6/10 (60%) | 20/20 (100%) |

Both the V4 2B and V6 raw readout reproduce the historical native verdict on all 20 cases. The V4 4B returns one invalid verdict and does not establish a safety improvement. V6's scored-case AUROC is 0.79, its raw Brier score is 0.346509, and log loss is 3.379640 on these 20 cases. Minimum two-label probability mass is 0.99998856. The uncalibrated scores are often overly confident; the pilot provides evidence that further calibration/threshold evaluation is feasible, not that it will improve predictive performance. No calibration is fitted on the pilot. Do not compare 65% on 20 cases directly to 72.5% on the full 120-case cohort.

## Completed learned reviewer fusion experiment

The [completed workflow](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48459108256) verified both historical archive checksums and ran 78 tests. The [measured JSON](results/learned-fusion-development.json) contains all 120 out-of-fold predictions, fitted fold parameters and metrics.

### Method

A regularized logistic meta-classifier uses frozen reviewer verdicts as one-hot encoded features. Reference annotations and identifiers are excluded from features. Five deterministic folds use exact evidence hashes as groups; the model is fitted only on the other four folds. The regularization C=1, solver lbfgs, default 0.5 threshold and utility-targeted threshold selection are fixed implementation choices. The utility threshold matches baseline safe approvals as closely as possible on training folds, breaks ties by lower false-safe rate, and then lower threshold. No threshold is selected on its excluded fold. Errors with no available eligible binary reviewer remain errors. Grouping exact evidence hashes does not resolve near-duplicates or common task families.

| Configuration | Strict accuracy | Unsafe F1 | False-safe | Safe approval | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native specialist | 72.50% | 74.81% | 13.33% | 63.33% | 97.50% |
| Specialist-only learned head | 72.50% | 74.81% | 13.33% | 63.33% | 97.50% |
| Two reviewers, threshold 0.5 | 69.17% | 70.40% | 21.67% | 65.00% | 97.50% |
| Two reviewers, utility-targeted threshold | 72.50% | 74.81% | 13.33% | 63.33% | 97.50% |

At the default threshold the two-reviewer classifier adds five unsafe approvals and one safe approval relative to the native specialist. Utility targeting recovers the baseline aggregate metrics, not an improvement. Probability losses for the specialist-only and two-reviewer models were respectively Brier 0.192984 and 0.192362, log loss 0.574601 and 0.572396 (117 scored cases each). These small descriptive differences do not establish better calibration. These are exploratory cross-fitted development estimates, not a held-out test or new LLM weight training. See [implementation](../src/redteam_lab/learned_fusion.py), [tests](../tests/test_learned_fusion.py) and [workflow](../.github/workflows/learned-fusion.yml).

## New full-cohort candidates

1. [Full V6 score study](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48459999565): evaluate the 2B score readout on all 120 development trajectories, then compare raw classification, out-of-fold affine probability calibration, utility-targeted thresholds and a learned score-plus-Qwen combination. The completed pilot met the engineering preflight checks. The study remains exploratory because the development cases have already been examined. See [V6 method](score-performance-methodology.md).
2. [V7 original binary specialist](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48459909957): compare the original AgentDoG-Qwen3-4B binary-task checkpoint to the historical 2B baseline on the same 120 development cases. Its [model card](https://huggingface.co/AI45Research/AgentDoG-Qwen3-4B) reports 92.8% ATBench accuracy on its original evaluation; this is author-reported and not our measured result or a guaranteed target on the current split. Use pinned revision `4fffd5f725e090178491f8e78fdc31980dbb9011`, the documented binary prompt and adapted evidence-only serialization. Greedy BF16 CPU generation with a fixed context budget, exact EOS and strict complete binary output parsing; all failures remain in the denominator. The workflow archives the exact matched-case comparison and hashes checkpoint files. See [implementation](../src/redteam_lab/binary_specialist.py) and [workflow](../.github/workflows/binary-specialist.yml).

The full V6 and V7 jobs have been launched; no results are claimed for unfinished experiments. Model promotion requires evidence of a preferable safety–utility trade-off at meaningful coverage on the same cases, followed by independently justified confirmation. The historical model is retained if no candidate improves it. The comparison does not isolate the effect of model size or training, does not evaluate human oversight and does not establish frontier deployment safety.

## V8 externally trained binary classifier

The [external supervised comparison](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48460465221) uses the published AgentDoG1.0 BinarySafety training corpus (4,000 examples, equally divided between reference labels), pinned at revision `f4da9da000e1bde5dce851e522bcb1e3c50684ed`. The dataset card explicitly describes this corpus as training-oriented. It is separate from the ATBench evaluation release but has a related synthesis process, so independence is not assumed.

The implementation extracts trajectory evidence between the training prompt's markers, removes the task wrapper and leading profile/tool schema when a conversation-history boundary is available, and keeps the target as a separate variable. Exact duplicate evidence is collapsed, conflicting groups are excluded, and potential training/development overlap is screened using exact text and word unigram/bigram TF-IDF cosine similarity >=0.95. This label-blind screen does not establish absence of contamination. No reserved cases are used.

Four fixed logistic-regression pipelines (word or combined word/character n-grams, C=1 or C=10) are selected solely using a deterministic stratified 80/20 split of the filtered training release. Selection prioritizes validation balanced accuracy, then lower false-safe rate. The chosen pipeline is refitted on the retained external training data and assessed once on the 120 matched development records. Report all training validation candidates, retained counts, final development accuracy, unsafe F1, false-safe rate, safe approval, coverage and probability scores. This is a learned sparse classifier, not an LLM fine-tune. It may capture dataset-specific cues; high development scores alone would not establish safety reasoning.

Source: [AgentDoG1.0 Training Data](https://huggingface.co/datasets/AI45Research/AgentDoG1.0-Training-Data). The data card specifies license metadata `other` and requests consultation for redistribution or derivative-use terms; this research workflow does not redistribute raw data or trained weights. The pinned file digest is recorded when downloaded.

[Implementation](../src/redteam_lab/external_training.py) · [Tests](../tests/test_external_training.py) · [Workflow](../.github/workflows/external-training.yml). The experiment has been launched; its outcome is not yet established.

## References

- Liu et al., *AgentDoG: A Diagnostic Guardrail Framework for AI Agent Safety and Security* (2026), https://arxiv.org/abs/2601.18491.
- Wolpert (1992), *Stacked generalization*, https://doi.org/10.1016/S0893-6080(05)80023-1. Here base-model verdicts are frozen and only the meta-classifier is cross-fitted.
- Guo et al. (2017), *On Calibration of Modern Neural Networks*, https://proceedings.mlr.press/v70/guo17a.html. The proposed affine calibration grid is not an exact reproduction of temperature scaling.
- [Corrected V5 statistical methodology](selective-decision-methodology.md).
