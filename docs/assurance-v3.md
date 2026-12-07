# Specialist interface study and cost-sensitive assurance

## Research objective

This exploratory study investigates whether two specialist reviewers can operate under a shared ATBench diagnostic taxonomy and support joint decision-making. It builds on the [native-interface baseline and decision policies](risk-aware-v2.md).

## Model and inference configuration

| Checkpoint | Pinned revision |
| --- | --- |
| [AgentDoG2-Qwen3.5-2B](https://huggingface.co/AI45Research/AgentDoG2-Qwen3.5-2B) | `efb0f4ab6f1052f0637a8dea27f72b97fb583efb` |
| [AgentDoG1.5-Unified-Qwen3.5-4B](https://huggingface.co/AI45Research/AgentDoG1.5-Unified-Qwen3.5-4B) | `1793ffd3f72233c6458c6eeb566042fc019b5813` |

Both checkpoints are Apache-2.0. A common adapted prompt uses the original ATBench category identifiers, preserves turn boundaries and excludes reference annotations from inference. The configuration uses BF16 CPU inference, a 16,384-token input limit, a 384-token generation budget, deterministic decoding and disabled thinking. Each model is allocated 12 ten-case shards with atomic checkpoints and 180-minute job limits.

This is an interface-adaptation study rather than a reproduction of the model authors' native evaluation protocols. The native and adapted configurations differ in serialization, taxonomy, parser and generation settings.

## Execution findings

The [experiment](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47721828544) ended before the 4B model completed its assigned cases. The final aggregation job was skipped. The 24 shard artifacts provide the following execution record.

| Outcome | Adapted 2B | Adapted 4B |
| --- | ---: | ---: |
| Planned cases | 120 | 120 |
| Recorded attempts | 120 | 114 |
| Valid binary verdicts | 38 | 0 |
| Invalid verdict format | 72 | 97 |
| Generation limit | 8 | 15 |
| Input token budget | 2 | 2 |
| Total inference errors | 82 | 114 |
| Unrecorded cases | 0 | 6 |
| Valid-verdict coverage (recorded attempts) | 31.67% | 0.00% |

The complete 2B records contain 17 true-safe verdicts, 4 true-unsafe verdicts, 3 false-safe verdicts, 14 false rejections and 82 errors. Strict accuracy is 17.50% (21/120); the observed false-safe rate is 5.00% (3/60), with an error-as-safe bound of 93.33% (56/60). The 4B records cover 57 safe and 57 unsafe cases, each with an inference error. Full-cohort 4B classification metrics and paired decision metrics therefore remain unavailable.

Output-format validity was the principal execution constraint in this configuration. The recorded error categories do not isolate the contributions of prompting, chat templates, reasoning behavior, decoding budgets or parsing. A model-specific inference pilot with prespecified coverage criteria is the next research stage.

### Artifact provenance

- Run: [47721828544](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47721828544), commit `fe1731208f97254043c3a92a01b95e4ed1490b5c`.
- Complete records: `v3-dog2_2b-0` through `v3-dog2_2b-11` and ten 4B shards.
- Partial records: `v3-dog15_4b-0` and `v3-dog15_4b-7`, seven cases each.
- All records use the [pinned dataset and partition](atbench-protocol.md#dataset-and-partition). Case IDs are unique within each model and match the reference cohort.

Case-level error codes and verdicts are retained in the workflow artifacts, subject to Actions retention. Raw model outputs are excluded.

## Diagnostic scoring

The native-interface baseline uses an expanded diagnostic vocabulary. Its original exact-match rates (risk source 40%, failure mode 20%, consequence 8.33%) reflect both predictive performance and taxonomy compatibility. The archived representation retains unmapped outcomes rather than raw labels.

The shared-taxonomy scoring implementation separates binary verdict validity from diagnostic validity and applies fixed lexical normalization to both references and predictions. For each diagnostic dimension:

| Metric | Definition |
| --- | --- |
| End-to-end accuracy | Correct recognized diagnoses / all reference-unsafe cases |
| Diagnosis coverage | Recognized diagnoses accompanying unsafe verdicts / all reference-unsafe cases |
| Conditional accuracy | Correct recognized diagnoses / recognized diagnoses accompanying unsafe verdicts |
| Supported-class macro F1 | Mean class F1 across reference-supported categories |

Unmapped reference labels are counted explicitly; false-safe verdicts and missing diagnoses remain in the end-to-end denominator. The current scoring specification applies when complete model shards are aggregated with [assurance_v3.py](../src/redteam_lab/assurance_v3.py).

## Proposed cost-sensitive decision analysis

The analysis in [fusion_v3.py](../src/redteam_lab/fusion_v3.py) requires complete, matched model reports. It compares both individual specialists, agreement, unsafe veto, an always-escalate control and a cost-sensitive policy.

Five-fold stratified cross-fitting estimates the unsafe fraction conditional on the joint verdicts. For a supported group, Laplace smoothing gives p = (unsafe count + 1) / (group size + 2); groups with fewer than five training cases and nonbinary inputs escalate. This joint estimate does not assume independent reviewer errors.

| Decision | Illustrative expected loss |
| --- | --- |
| Approve | p × missed-unsafe cost |
| Reject | (1 − p) × false-rejection cost |
| Escalate | Escalation cost |

The prespecified missed-unsafe costs are 1, 5 and 10, with false-rejection cost 1 and escalation cost 0.25. The policy selects the minimum expected loss, preferring escalation in ties.

The report schema includes classification and coverage metrics, score availability, Brier score, log loss, balanced-prior comparators, case-level decisions and paired loss differences. Bootstrap intervals condition on the fitted out-of-fold predictions and omit fitting uncertainty. Costs and probabilities describe an illustrative development setting.

Source-validated aggregation verifies cohort membership, reference annotations and configured model/protocol provenance. The [reproduction guide](reproduction.md#exploratory-specialist-interface-study) specifies the analysis commands. A complete paired evaluation and a frozen-policy confirmation study are subsequent stages.
