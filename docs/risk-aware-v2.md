# Native-interface specialist evaluation and initial decision policies

Status: completed specialist development inference; see the [evaluation run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47400021957) and [results summary](../README.md#empirical-findings).

ATBench remains the only research dataset. The original paired Qwen experiment is
preserved as the baseline. The 880 confirmation trajectories remain untouched.

## Specialist baseline
Use [AgentDoG2-Qwen3.5-2B](https://huggingface.co/AI45Research/AgentDoG2-Qwen3.5-2B),
Apache-2.0, pinned revision efb0f4ab6f1052f0637a8dea27f72b97fb583efb. The authors
report ATBench accuracy 80.3% and unsafe F1 81.7%; these are external reference
results, not ours. Checkpoint training provenance and possible benchmark overlap
must be considered. The native prompt and chat template are used with our
explicit evidence-only serialization. This is an adaptation, not exact
reproduction of their evaluation. Do not feed reference labels or run tools.
Native diagnosis labels are normalized and checked against the published
benchmark vocabulary; unmapped labels count as incorrect, not guessed matches.
The original and new models have different inference runtimes and precision;
comparisons do not isolate model architecture or training effects.

## Decision policies
Compare the specialist alone, original structured Qwen reviewer, agreement-only
automatic decisions (disagreements/errors abstain), and unsafe-veto decisions.
An unsafe verdict is not proof of harm; an abstention is a hypothetical escalation,
not an empirically validated human review. Compare false-safe and safe-approval
rates on all attempts, unsafe F1, strict accuracy, error rate and automatic
decision coverage. Report paired case bootstrap differences against the specialist.
Shared weaknesses are possible; do not multiply marginal model error rates.

## Calibration exploration
Split the 120 development cases deterministically by label into 60 calibration
and 60 internal development-evaluation cases. Estimate the empirical unsafe
fraction in each pair-of-verdicts stratum using Laplace smoothing, requiring
at least five calibration cases. On the other 60, the prespecified .20/.80
policy approves below/equal .20, rejects above/equal .80, escalates otherwise.
Any nonbinary input escalates. Report a prespecified threshold sensitivity grid,
not a retrospectively chosen winner. These estimates reflect the balanced
development sample and are not calibrated real deployment risk. Report
automatic decision coverage alongside selective performance. This split
does not establish clean confirmation because earlier development results were
inspected. Freeze and independently evaluate the decision policy on the remaining
880 only after reviewing the development evidence.

## Runtime reliability
Use smaller BF16 specialist, 12 shards of 10 cases, exact token count and explicit
input limit; atomic case-level checkpoints and upload even on failure. Record
source checksum, model revision, prompt fingerprint and runtime. Partial reports
must never be accepted as complete. Keep the original Qwen retry separate.

## Acceptance for a research claim
Demonstrate lower false-safe rate relative to the specialist with explicit
coverage/utility costs, case-level uncertainty and an untouched confirmation
evaluation. No claim that fusion is better merely because it abstains more.
No claim of real-world harm probability, deployment authorization, or novelty
without further evidence. No confirmation results are reported for this study.
