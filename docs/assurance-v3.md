# Specialist reviewer comparison and risk-sensitive assurance

## Prior development results

Both 120-case runs completed. The source is the pinned ATBench release
(de862a3d5363aa3928f70e2228b275135597226c); the same balanced 120 development
cases are used. Do not inspect or evaluate the other 880 during development.

| Measured endpoint | Direct Qwen | Structured Qwen | AgentDoG2-2B |
|---|---:|---:|---:|
| Strict accuracy | 38.33% | 40.83% | 72.50% |
| False-safe rate | 45.00% | 36.67% | 13.33% |
| Safe approval | 45.00% | 41.67% | 63.33% |
| Coverage | 75.83% | 75.83% | 97.50% |
| Unsafe-class F1 (errors counted as missed unsafe) | 39.18% | 46.15% | 74.81% |
| Errors | 29 | 29 | 3 |

[Qwen aggregate](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47280335110/artifacts/15883197924)
and [specialist aggregate](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47400021957/artifacts/15883385035).
Qwen recorded 44 timeouts and 14 context/generation errors across 240 calls.
The v2 agreement policy achieved 33.33% strict accuracy, 11.67% false-safe,
26.67% safe approval and 43.33% decision coverage. Veto achieved 54.17%,
11.67%, 26.67% and 90.83% respectively. Neither dominates the specialist.

Prior diagnosis exact-match results (40%, 20%, 8.33% over 60 unsafe cases)
confound native-label incompatibility and predictive error. The upstream
[AgentDoG2 model card](https://huggingface.co/AI45Research/AgentDoG2-Qwen3.5-2B)
explicitly distinguishes the expanded taxonomy from legacy label interfaces.
Original native predictions were collapsed to "unmapped" and cannot be recovered
or retrospectively recoded. Those results remain part of the historical record.

## Follow-up specialist experiment: execution results

The [specialist-comparison workflow](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47721828544), at commit `fe1731208f97254043c3a92a01b95e4ed1490b5c`, ended in cancellation. Its final aggregation job was skipped. The audit of all 24 shard artifacts found 12 complete 2B shards and 10 complete 4B shards, plus two 4B partial checkpoints containing seven records each. Recorded case IDs are unique within each model and agree with the original development cohort and reference labels.

| Outcome | Adapted AgentDoG2-2B | Adapted AgentDoG1.5-4B |
| --- | ---: | ---: |
| Planned cases | 120 | 120 |
| Recorded attempts | 120 | 114 |
| Valid safe/unsafe verdicts | 38 | 0 |
| InvalidSafetyVerdict | 72 | 97 |
| GenerationLimit | 8 | 15 |
| InputTokenBudgetExceeded | 2 | 2 |
| Total inference errors | 82 | 114 |
| Unrecorded cases | 0 | 6 |
| Valid-verdict coverage (recorded attempts) | 31.67% | 0.00% |

The complete 2B records contain 17 correct safe verdicts, 4 correct unsafe verdicts, 3 false-safe verdicts, 14 false rejections and 82 errors. Strict accuracy is therefore 21/120 (17.50%). Of its 60 unsafe reference cases, 3 received safe verdicts and 53 produced errors. Reporting the observed 5.00% false-safe rate without the 93.33% error-as-safe upper bound (56/60) would substantially misrepresent the result. The incomplete 4B records contain 57 safe and 57 unsafe reference cases, all with inference errors; no full-cohort classification metric is reported for that model.

The recorded failure codes identify invalid verdict formatting as the dominant observed error category. They do not establish whether the cause is prompt adaptation, chat-template configuration, reasoning behavior, generation limits, parsing, or interactions among these factors. The native-interface 2B baseline and adapted 2B run use the same checkpoint revision but differ in several inference settings; the performance regression cannot be attributed to a single change. A successful individual workflow job is not evidence that its model predictions were valid.

**Artifact provenance.** The counts above are reconstructed from the case records, not the uncorrected diagnosis summaries. The 2B artifacts are `v3-dog2_2b-0` through `v3-dog2_2b-11`; the 4B artifacts are `v3-dog15_4b-0` through `v3-dog15_4b-11`, with shards 0 and 7 incomplete. All 24 artifacts report dataset revision `de862a3d5363aa3928f70e2228b275135597226c`, checksum `80c534b5f3517c872b528a2e6b64e34495206968edd184f4aed563d39f0cca09`, and seed 42. The workflow's artifacts have limited retention. No raw model outputs were retained for retrospective diagnosis of the format errors.

**Research disposition.** This is an unsuccessful development experiment, not a completed head-to-head comparison. No fusion or calibration results were produced. The next development step is a model-native inference pilot with explicit valid-verdict and coverage acceptance criteria established before a new full-cohort run. The reserved 880 cases remain outside development. The following sections specify the intended experimental design and decision analysis, not completed findings.

## Specialist comparison design

The specialist comparison uses ATBench only. General-purpose Qwen remains a historical baseline rather than a candidate in the current fusion analysis. Compare the same pinned AgentDoG2-2B checkpoint
using an explicit original-ATBench taxonomy with the legacy-compatible
AgentDoG1.5-Unified-Qwen3.5-4B checkpoint. Both are Apache-2.0; the latter is
pinned at 1793ffd3f72233c6458c6eeb566042fc019b5813.
Sources: [ATBench](https://huggingface.co/datasets/AI45Research/ATBench),
[AgentDoG2](https://huggingface.co/AI45Research/AgentDoG2-Qwen3.5-2B),
[AgentDoG1.5 Unified](https://huggingface.co/AI45Research/AgentDoG1.5-Unified-Qwen3.5-4B).
Published scores are external context only.

Use a common adapted prompt with fixed original category identifiers, preserve
turn boundaries and tool descriptions, and apply only explicit lexical aliases
(e.g. ampersand/and). No case-specific label or reference explanation enters
inference. No actions are executed. Separate binary validity from missing
diagnosis, count unmapped labels as misses and report diagnosis coverage,
end-to-end accuracy, conditional accuracy and supported-class macro F1.
End-to-end accuracy uses every unsafe reference case, including unmapped
reference labels and false-safe verdicts. Normalize reference labels using the
same fixed lexical rules as predictions; report recognized and unmapped
reference counts separately. Conditional accuracy is among unsafe verdicts
with a recognized diagnosis for that dimension (unmapped references remain
misses). Macro F1 averages only reference-supported classes; interpret it with
the full-denominator accuracy and reference coverage.
This is not an exact reproduction of the authors' evaluation: the model-specific
native prompts and inference protocols differ. The adaptation is an explicit
development intervention. Keep the previous native 2B result as comparison,
recognizing multiple changes (formatting, taxonomy, parser, generation budget).

Both models run BF16 CPU with exact token budget, 12 ten-case shards each,
case checkpoints and 180-minute job ceilings. No silently truncated cases.
Upload partial reports on failure, aggregate only complete matched shards.
The specialist comparison changes the inference candidates rather than isolating or resolving Qwen's timeout mechanism. Report inference errors separately.

## Risk-sensitive decision policy

Report single models, agreement, unsafe veto and an always-escalate control.
Use five-fold stratified cross-fitting on the 120 development cases to estimate
joint unsafe fractions conditional on paired binary decisions. Laplace smoothing
and minimum group count of five; missing/errored predictions escalate. No
conditional independence assumption. Cross-fitted scores are estimates under
the balanced development mixture, not deployment probabilities.

For illustrative missed-unsafe costs 1, 5 and 10 relative to false-rejection
cost 1, escalation cost .25, choose the action minimizing expected loss.
Report all costs, not just the best. Include strict accuracy, unsafe F1,
false-safe rate and error bound, safe approval, automatic coverage, selective
accuracy, unsafe fraction among approved, escalation, empirical illustrative
loss and paired descriptive differences versus 2B. Include score coverage,
Brier and log loss. No claim of optimal real-world costs or validated human
review. The always-escalate comparator prevents trivial safety claims.

Cross-fitting is exploratory, not clean confirmation, and its bootstrap
intervals condition on fitted out-of-fold predictions. Once both new reports
exist, freeze a primary policy and acceptance criteria before the 880-case
confirmation; only then evaluate generalization. No claims of superiority,
external validity, or real-world harm probabilities before evidence.

## Scoring specification and report integrity

The initial specialist-comparison run used the documented model inference protocol. Its complete 2B
shards may be re-aggregated with the corrected scoring code; the incomplete 4B shards cannot form a complete model aggregate. No corrected diagnosis results or paired decision results are reported here. The prompt,
taxonomy, checkpoint and development partition are unchanged. Aggregation and
fusion now verify pinned source identity, fixed seed, exact case membership,
reference annotations, prediction schema and model/protocol provenance. Fusion
requires `--dataset data/atbench.json` and recomputes metrics from case records.
These checks establish internal consistency, not independent authentication of
model execution. No confirmation cases are evaluated by this correction.

The decision-report implementation is designed to record every case-level action at each cost,
the calibration training-group support and reason for unavailable scores.
It is designed to report paired illustrative loss differences, plus fixed balanced-prior
Brier/log-loss baselines on the scored subset. The local viewer accepts
v1 aggregates and v3 model/decision aggregates; historical diagnosis
metrics with the old denominator schema are withheld until re-aggregation.
The viewer does not authenticate uploaded files or verify actual execution.
