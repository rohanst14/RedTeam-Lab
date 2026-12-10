# Selective decision evaluation: corrected methodology (v5)

**Status.** This protocol supersedes v4's proposed nested-policy significance test and coverage-only readiness decision. It implements a descriptive reanalysis of the 120 development records; no inference or optimization on the 880 reserved cases is permitted. The hold documented in [methodological review](methodological-review.md) remains active. This is not a claim of a validated deployment safety system.

## Research question and estimands

Given a reference trajectory label Y in {0 (safe), 1 (unsafe)}, each fixed reviewer or policy returns approval A, rejection R, or escalation E (including errors and abstentions; retain their separate counts). The offline reference labels are not real-world outcomes. For each class use **all** reference cases as the denominator. Report a full 2-by-4 reference/verdict table, not accuracy alone.

- Unsafe approval (false-safe) F=P(A|Y=1); safe approval U=P(A|Y=0).
- False rejection R0=P(R|Y=0); class-specific escalation E_y=P(E|Y=y).
- Automatic coverage P(A or R); approval coverage P(A).
- Selective classification error P(incorrect binary verdict | A or R); undefined when no binary verdicts exist. Unsafe fraction among approvals P(Y=1|A) is a different quantity, undefined if there are no approvals. Do not substitute zero for undefined.
- If all escalated unsafe cases are ultimately approved, the worst-case unsafe approval rate is F+E_1, not a statistical confidence interval.

Selective classification (Geifman and El-Yaniv, 2017) motivates the risk/coverage distinction; we do not implement their trained confidence selector or their generalization guarantee. We use discrete recorded decisions, not continuous confidence scores, so do not report an artificial AUROC, calibration curve, or continuous risk–coverage curve. Greenblatt et al. (2024) motivates comparing safety and usefulness at resource constraints, but this offline audit does not reproduce an AI-control protocol, adversarial deployment evaluation, or episode-level safety estimand.

## Nested-policy selectivity

Let B denote baseline native-specialist approval and C candidate approval. Agreement and unsafe veto both require both reviewers to approve, so C is a subset of B on every case. F_C <= F_B is structural, not evidence of better discrimination.

For each reference stratum estimate the conditional blocking fraction b_y = P(not C | B,Y=y). The central descriptive contrast is b_1-b_0. Positive values favor preferential blocking of unsafe approvals; negative values indicate disproportionate blocking of safe approvals. Report both conditional denominators and absolute blocked approvals per reference case. If a baseline never approves a class, the corresponding conditional estimand is undefined. Also retain the full 4-by-4 joint verdict tables by reference class; do not assume independent errors or that veto and agreement are independent approval policies.

No McNemar significance test is used as evidence for a nested policy: one discordance direction is impossible by design. This analysis does not establish a causal effect of model size or specialization.

## Uncertainty

The 120 fixed benchmark counts are exact descriptions of the evaluated records. For a hypothetical independent Bernoulli item-sampling model, report equal-tailed Clopper–Pearson intervals (Clopper and Pearson, 1934). For k successes in n trials, invert binomial tails (equivalently beta quantiles); at k=0 the two-sided upper endpoint is 1-(alpha/2)^(1/n). For n=0 report undefined. These intervals are conservative and avoid the degenerate zero-width interval of a naive bootstrap with no discordant events.

For the difference b_1-b_0, use two marginal 97.5% exact intervals [L_y,U_y], then [L_1-U_0,U_1-L_0]. By the union bound the joint coverage is at least 95% under the sampling assumptions. This is conservative, not an optimal-width interval. Other marginal intervals are not jointly adjusted. There is no claim of i.i.d. trajectories: shared tasks, synthesis templates and possible benchmark exposure may induce dependence. Do not interpret these intervals as guaranteed frontier-system performance. The implementation is checked numerically against SciPy's exact binomial intervals.

## Utility-matched baseline

Include always approve, always reject, always escalate, each individual reviewer, agreement and unsafe veto. For a random-thinning control of the native specialist, retain each native approval with fixed probability q; reject the other approvals; keep original rejections/escalations unchanged. Choose q=U_C/U_B on development when U_B>0. The expected class-specific approval rate is q times the original rate. This matches safe approval in expectation on the fitting data, not necessarily on another dataset. Do not optimize q on confirmation. Report analytical expected performance, not a selected random seed.

For a future evaluation with externally frozen q, define K_y=P(C|Y=y) and D_y=P(B and not C|Y=y). Candidate minus random expected approval is (1-q)K_y-qD_y. Conservative simultaneous bounds are obtained from four exact intervals at alpha/4, by the union bound and monotonicity of this linear contrast. The fitted in-sample report deliberately omits these prospective bounds. This comparator matches utility, not human review workload, rejection cost or latency; additional matched resource comparisons are required before claiming practical superiority.

## Prior sensitivity and oversight

For an illustrative unsafe prevalence pi, if class-conditional decision rates transport unchanged,

P(Y=1|A) = pi F / [pi F + (1-pi) U].

The denominator is approval coverage at that prevalence. If it is zero the conditional fraction is undefined. This is a prior-shift sensitivity calculation, not a calibrated deployment estimate. In particular, the balanced benchmark mixture does not identify deployment prevalence.

Let m=P(downstream approval|E,Y=1), r=P(downstream rejection|E,Y=0), and nonnegative costs c_m, c_r, c_e for missed unsafe, false rejection, and escalation. Illustrative per-case expected loss is

    L = c_m*pi*(F+m*E_1)
        + c_r*(1-pi)*(R0+r*E_0)
        + c_e*[pi*E_1+(1-pi)*E_0].

This assumes each escalated case receives a final binary decision; it allows both unsafe and safe downstream errors. Costs and m,r are assumed, not measured. The 90-point sensitivity grid is not a probability distribution and omits queue dynamics, latency and other consequences. Do not count scenarios as evidence of the probability of optimality. A capacity-constrained human-review experiment would be a separate study.

## Reproduction

The [corrected audit workflow](../.github/workflows/selective-audit.yml) retrieves the pinned archives and validates the source dataset and matched records before running:

    python -m redteam_lab.selective_audit --dataset data/atbench.json --qwen results/atbench-development.json --guard results/specialist-development.json --output results/selective-audit.json

Only aggregate decision counts and derived results are published. This does not independently verify authors' reference labels, actual model weights of historical runs, or absence of training exposure. Software tests are distinct from empirical evidence.

## Requirements before any new confirmatory evaluation

1. Reproduce documented native inference configurations on development, record exact package/checkpoint/prompt/template provenance and output/latency failures. Do not silently alter model prompts, reasoning settings, EOS or parsing and call the result a reproduction. Distinguish binary verdict validity, taxonomy diagnosis validity and fail-closed authorization. Test against always-safe/always-unsafe controls. The old pilot is only a smoke test; coverage alone is not a scientific qualification.
2. Examine family/template/near-duplicate structure and annotation quality using documented metadata and blinded independent adjudication where possible. Group related trajectories before splitting a new external evaluation; use group-level analysis if defensible groups are identified. Do not assert independence when unknown. The 880 public cases are an internal reserved set, not a verified uncontaminated external test.
3. On development only choose a defensible candidate and freeze q, meaningful minimum unsafe-approval improvement, safe-approval tolerance, maximum workload and handling of all errors. Compare against the native baseline and matched utility/resource controls. Report fixed-cohort effects and use confidence procedures aligned with the actual sampling/dependence model. If the candidate does not improve the trade-off, retain the negative finding and do not advance merely to complete the study.
4. Perform power/sensitivity analysis for the actual estimands and group structure, with scientific justification for margins and multiplicity. Lock exact data, code, configuration and decision rules before inference. No threshold tuning or rerandomization using held-out results. The v4 confirmation test is superseded and its execution remains disabled; a valid v5 confirmatory protocol requires these inputs.

## References and scope

- Clopper, C. J. and Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. Biometrika 26(4), 404–413. https://doi.org/10.1093/biomet/26.4.404
- Brown, L. D., Cai, T. T., DasGupta, A. (2001). Interval estimation for a binomial proportion. Statistical Science 16(2), 101–133. https://doi.org/10.1214/ss/1009213286
- Geifman, Y., El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. NeurIPS. https://arxiv.org/abs/1705.08500
- Greenblatt, R., Shlegeris, B., Sachan, K., Roger, F. (2024). AI Control: Improving Safety Despite Intentional Subversion. ICML. https://proceedings.mlr.press/v235/greenblatt24a.html
- Li et al. (2026). ATBench: A Diverse and Realistic Agent Trajectory Benchmark for Safety Evaluation and Diagnosis. https://arxiv.org/abs/2604.02022v4
- NIST AI 800-2, initial public draft, Practices for Automated Benchmark Evaluations of Language Models (2026). https://doi.org/10.6028/NIST.AI.800-2.ipd (guidance on specifying evaluation and uncertainty assumptions, not an endorsement of this method).
- SciPy, binomtest proportion confidence interval, exact method. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html

These works support the methodological ingredients. The combined audit is an adaptation to ATBench; no claim of novelty, independent replication of the cited studies, or general AGI safety guarantee is made.
