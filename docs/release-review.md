# Research and implementation review

## Findings and corrections

| Issue | Review finding | Resolution |
|---|---|---|
| Incomplete default-branch implementation | The README described predictive extensions whose code and tests existed only on a research branch | Include the corresponding source and tests in the current release |
| Expiring evidence | Most per-case outputs depended on Actions artifacts | Recover nine archives, verify their published ZIP digests and preserve original JSON bytes with a manifest |
| Relative headline metrics | 89.1% accuracy gain compares 87/120 with 46/120; it is not an 89.1-point gain | Retain raw numerators, percentage-point change and relative change in claim accounting |
| Restrictive veto interpretation | 12.5% fewer unsafe approvals means 8 to 7, while legitimate approvals fall from 38 to 16 | Report safety, utility, coverage, trivial controls and matched analytical thinning together |
| Nested paired test | A legacy function returned a paired-significance p-value for a structurally nested approval rule | Mark that p-value inapplicable; disable unsupported legacy confirmation analysis |
| Incomplete expansion hold | The shared diagnostic-interface CLI still permitted expansion despite the documented hold | Reject new expansion through that entry point; preserve historical aggregation |
| Weak record validation | Some metrics and joins silently accepted malformed labels, unknown decisions or duplicate IDs | Add shared strict classification contracts and explicit duplicate checks |
| Shard provenance | General-review aggregation trusted a consistency flag without comparing start/end metadata | Compare the metadata values directly |
| Reference integrity | Native-specialist aggregation did not validate diagnostic reference annotations | Check them against the declared source cohort |
| Invalid probabilities | Probability-loss helpers did not reject nonfinite or out-of-range input | Validate finite probabilities before scoring |
| Interrupted collection | Baseline collectors could lose the first interrupted attempt or overwrite an existing output | Persist started-attempt checkpoints, use atomic writes and refuse existing inference outputs |
| Training-configuration mismatch | Source defaults differed from the completed experiment | Match the recorded configuration and distinguish the unverified extension |
| Presentation drift | Historical “launched” status and branch-only links appeared alongside completed results | Provide an integrated report and read-only generated presentation |

## Statistical interpretation

The fixed development cohort has 60 trajectories per reference label. The reported
false-safe rates use all unsafe attempts; strict accuracy retains errors and
abstentions. Probability losses use only the explicitly scored subset. The raw
2B score and affine-calibrated score both use 117 cases, with three missing scores.
Their missingness is class-dependent: all three are reference-unsafe. Scored-case
loss improvements therefore cannot establish improved all-case decisions.

Five-fold estimates reuse a repeatedly examined development cohort. All 120 exact
evidence hashes are distinct; exact-hash grouping does not establish task-family
independence. Overlapping training folds also prevent treating the 120 predictions
as independent draws of a learned policy. Neither a higher internal validation score
nor a smaller Brier loss alone establishes calibration under deployment shift.

Agreement and veto share the same approval event. Their reduction in approvals
relative to a constituent is mechanically nested, so a symmetric-discordance null
is an unsuitable primary test of safety improvement. Conditional blocking and the
analytical random-thinning comparator describe discrimination at observed utility;
the comparator is fitted in sample and is not a prospective randomized baseline.
Exact-binomial intervals assume independent within-stratum cases, not established
independence of these generated trajectories. Scenario costs and prevalence remain
hypothetical, with no measured human-escalation or operational-harm outcomes.

## What verification establishes

The release checks original recovered bytes, cohort labels and evidence hashes;
reconstructs all 13 classifier tables; refits the calibration and learned heads;
rebuilds the selective audit; and checks 114 exact intervals against SciPy. The
recorded training trace and checkpoint-selection rule are checked.
No reserved-cohort model inference is performed.

This validates recorded prediction accounting and derived analysis. Original raw
LLM generations and the trained MiniLM checkpoint are absent; their authenticity
cannot be reconstructed from aggregate predictions. Encoder training is not repeated
by the offline verifier. Source labels are reproduced rather than independently
adjudicated. Stronger generalization claims require independent task groups,
model-exposure investigation, label review and a new prespecified evaluation.

[Integrated report](research-report.md) · [Verification output](results/release-summary.json)
