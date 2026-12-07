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

The initial specialist-comparison run uses the same model inference protocol. Re-aggregate its complete
shards with the corrected code before quoting diagnosis metrics. The prompt,
taxonomy, checkpoint and development partition are unchanged. Aggregation and
fusion now verify pinned source identity, fixed seed, exact case membership,
reference annotations, prediction schema and model/protocol provenance. Fusion
requires `--dataset data/atbench.json` and recomputes metrics from case records.
These checks establish internal consistency, not independent authentication of
model execution. No confirmation cases are evaluated by this correction.

The decision report records every case-level action at each cost,
the calibration training-group support and reason for unavailable scores.
It reports paired illustrative loss differences, plus fixed balanced-prior
Brier/log-loss baselines on the scored subset. The local viewer accepts
v1 aggregates and v3 model/decision aggregates; historical diagnosis
metrics with the old denominator schema are withheld until re-aggregation.
The viewer does not authenticate uploaded files or verify actual execution.
