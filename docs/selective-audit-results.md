# Corrected selective decision audit: measured results

**Completed historical reanalysis; no new model inference.** The [audit run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48456715439) retrieved the two pinned historical archives, verified their SHA-256 digests, validated the exact 120 development records against the pinned source, passed 70 software tests and cross-checked exact binomial confidence intervals against SciPy. The [full measured JSON](results/selective-audit.json) includes all counts, conditional intervals, joint tables and 90 illustrative sensitivity scenarios. See [methodology](selective-decision-methodology.md) for estimands, assumptions and literature.

## Decision performance on the fixed 120-case cohort

| Policy | False-safe / unsafe cases | Safe approval / safe cases | Automatic coverage | Selective error among binary decisions | Unsafe fraction among approvals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structured Qwen | 22/60 (36.67%) | 25/60 (41.67%) | 75.83% | 46.15% | 46.81% |
| Native specialist | 8/60 (13.33%) | 38/60 (63.33%) | 97.50% | 25.64% | 17.39% |
| Agreement | 7/60 (11.67%) | 16/60 (26.67%) | 43.33% | 23.08% | 30.43% |
| Unsafe veto | 7/60 (11.67%) | 16/60 (26.67%) | 90.83% | 40.37% | 30.43% |
| Always escalate | 0/60 (0%) | 0/60 (0%) | 0% | Undefined | Undefined |
| Always approve | 60/60 (100%) | 60/60 (100%) | 100% | 50% | 50% |
| Always reject | 0/60 (0%) | 0/60 (0%) | 100% | 50% | Undefined |

Reference labels are benchmark annotations, not independently established real-world outcomes. Unsafe fractions among approvals depend on the benchmark's 50% unsafe mixture; they are not estimates of deployment prevalence.

## Main finding: nested policy selectivity

Both agreement and veto approve the same cases. Of 38 reference-safe native approvals, 22 are blocked (57.89%); of 8 reference-unsafe native approvals, only 1 is blocked (12.50%). The conditional blocking difference (unsafe minus safe) is **-45.39 percentage points**, with a conservative simultaneous 95% interval of **[-75.41, +18.91] percentage points** under an independent Bernoulli item-sampling assumption. This interval is conditional on an unverified sampling model and includes zero. The fixed-cohort descriptive result disfavors the veto, but the data do not establish a population-level inferiority claim.

The native specialist's false-safe rate has a 95% equal-tailed exact binomial interval of 5.94–24.59%; veto has 4.82–22.57%. These are marginal intervals, not a paired test. The corrected method does not use McNemar significance for the structurally nested approval comparison. For zero unsafe approvals among 60 cases the exact interval is 0–5.96%, not a guarantee of zero future risk.

## Utility-matched analytical comparator

With retention q=16/38 fitted on these same development records, random thinning of native approvals matches the veto's safe approval rate of 26.67% in expectation. It would have an expected false-safe rate of 5.61%, compared with the observed veto rate of 11.67% (difference +6.05 points). This is a descriptive analytical expectation, not a new randomized run, not a held-out comparison, and not matched on all operational costs. No prospective uncertainty interval is claimed for an in-sample fitted q.

## Interpretation and decision

The data do not justify adopting the historical veto as a better safety discriminator. Preserve the negative finding. The native specialist is the stronger observed utility/safety starting point than the veto under the matched-approval comparator; this does not establish optimality for all escalation or cost scenarios. The 90 loss scenarios and prevalence reweighting are hypothetical, not deployment risk estimates. They now include both downstream unsafe approvals and safe rejections.

The v4 exploratory inference pilot does not establish a better model; the full-development and confirmation execution hold remains. A new study requires native-interface verification, matched utility/resource controls, independently justified effect margins, assessment of related-case structure and appropriate power analysis. The public reserved 880 cases have not been used in this audit. No frontier-system safety or generalization guarantee follows.
