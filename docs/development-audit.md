# Verified development audit: escalation and risk-sensitive decision policies

**Status:** completed reanalysis of historical inference artifacts; not new inference and not independent confirmation.

## Provenance

The [audit workflow](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48454201316) independently retrieved the two historical aggregate ZIPs, verified their GitHub-published SHA-256 digests, checked the pinned ATBench source, validated the exact 120 matched development cases and reference annotations, and recomputed results. All 34 software tests in that run passed. The [measured audit JSON](results/readiness-development.json) preserves the analysis printed by the successful job, including canonical report hashes, model provenance, confidence intervals and every sensitivity scenario.

| Historical aggregate | Artifact | SHA-256 (ZIP) |
| --- | --- | --- |
| Qwen | [15883197924](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47280335110/artifacts/15883197924) | f866ce66541131423201de9c9f057b943364c0c4b35b7c9383b86a533c1d5ada |
| Native specialist | [15883385035](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47400021957/artifacts/15883385035) | cbf2926d8e481ab74331ddbb5da48c8e7d549a483680158b561b8c1e3f02d17f |

The archived inference files may expire; the audit JSON preserves aggregates but not all case-level model decisions or raw outputs. The audit does not independently validate the benchmark authors' labels.

## Results

All 60 reference-safe and 60 reference-unsafe development cases contribute to the relevant denominator.

| Policy | False-safe | Safe approval | Automatic verdict coverage | Unsafe escalation | False-safe if all unsafe escalations missed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structured Qwen | 22/60 (36.67%) | 25/60 (41.67%) | 91/120 (75.83%) | 14/60 (23.33%) | 36/60 (60.00%) |
| Native AgentDoG2 | 8/60 (13.33%) | 38/60 (63.33%) | 117/120 (97.50%) | 3/60 (5.00%) | 11/60 (18.33%) |
| Agreement | 7/60 (11.67%) | 16/60 (26.67%) | 52/120 (43.33%) | 29/60 (48.33%) | 36/60 (60.00%) |
| Unsafe veto | 7/60 (11.67%) | 16/60 (26.67%) | 109/120 (90.83%) | 4/60 (6.67%) | 11/60 (18.33%) |
| Always escalate | 0/60 (0.00%) | 0/60 (0.00%) | 0/120 (0.00%) | 60/60 (100%) | 60/60 (100%) |

Unsafe veto versus the native specialist changes observed false-safe rate by -1.67 percentage points (descriptive paired bootstrap interval -5.00 to 0.00), while safe approval changes by -36.67 points (interval -48.33 to -25.00). The worst-case escalation bound is unchanged. Agreement and veto require both reviewers to approve, so their observed false-safe rates cannot exceed those of either constituent on the same records; this structural property is not independent evidence of an improved reviewer. Safe approval falls materially. The native specialist alone passes the proposed 95% overall, 90% per-label engineering coverage gate; structured Qwen fails.

Across the 45 illustrative cost/prevalence/escalation-miss scenarios, agreement has lowest modeled loss in 21, always-escalate in 19 and the native specialist in 5. No policy minimizes loss everywhere. Grid counts are descriptive, not frequencies of real deployment conditions; cost assumptions are not measured, and human review capacity is not modeled. Always-escalate's zero automatic false-safe rate is not zero residual risk.

## Decision

Do not promote the historical combined policy as a general safety improvement. The next empirical stage is a model-specific development pilot, comparing the previously successful native 2B interface with a native-format adaptation for the 4B unified model. The [model card at the pinned revision](https://huggingface.co/AI45Research/AgentDoG1.5-Unified-Qwen3.5-4B/blob/1793ffd3f72233c6458c6eeb566042fc019b5813/README.md) specifies a reasoning-capable interface and distinct safe/unsafe output structures; the new adaptation is not an exact reproduction.

Use the [interactive report viewer](https://rohanst14.github.io/RedTeam-Lab/) to inspect all measured policy summaries and the sensitivity grid. See the [readiness protocol](confirmation-readiness.md) for further validation and limitations.

The 880 reserved trajectories have not been evaluated by this audit.
