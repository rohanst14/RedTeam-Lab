> Historical v4 design review: this hold concerns shared diagnostic-interface expansion and legacy confirmation. The completed current development release is described in the [release review](release-review.md).

# Methodological review — expansion on hold

**Status:** The verified historical 120-case reanalysis remains valid as a descriptive benchmark audit. The v4 pilot is exploratory. The full-development workflow and new confirmation CLI freeze/run stages are on hold pending scientific redesign. No new model-performance or confirmation claim is justified by passing software tests.

## Problems identified

1. The pilot gate measures binary output availability, not accuracy. The existing synthetic test explicitly allows an all-safe classifier to pass. Coverage is useful as an engineering smoke test, but is insufficient for advancement to a safety confirmation experiment. Model qualification must use unsafe-class sensitivity, safe-case utility, class-conditional error handling and uncertainty alongside coverage.
2. Agreement and unsafe veto have identical approval events: both require both reviewers to approve. Comparing either to a constituent reviewer mechanically reduces approval counts. The conditional exact discordance test in paired_study.py assumes symmetric discordance under the null; one direction is structurally impossible for this nested approval rule. A p-value from that test is not compelling evidence of a practically better safety policy. Define meaningful reductions in unsafe approvals at matched utility and resource use, rather than testing any reduction against zero.
3. The current percentile bootstrap can return zero-width intervals when a rare paired event is unobserved. It should not be used as definitive evidence of safe-approval noninferiority. For a nested approval policy, quantify the fraction of blocked approvals separately in each reference stratum using appropriate binomial bounds (conditional on independent cases), and account for related-trajectory dependence where justified.
4. The v4 parser separates binary verdict validity from diagnostic-field presence. This is reasonable for a binary classification endpoint, but an incomplete diagnostic output must not be treated as a complete assurance decision. Distinguish label scoring from authorization semantics; preserve all missing-field errors. The pilot has not demonstrated valid diagnostic accuracy.
5. The two specialist configurations differ in model, prompt, reasoning mode, serialization and inference settings. Comparisons evaluate whole configurations, not isolated causal effects of model size, reasoning or specialist training. An interface ablation must hold all other factors fixed where feasible.
6. The 45 scenario grid uses hypothetical prevalence, costs and escalation failure rates. It omits review capacity, safe-case downstream errors and other operational costs. Scenario counts do not estimate the probability that a policy is optimal. Treat the loss analysis as illustrative sensitivity, not measured deployment or severe-harm risk.
7. The 880 public ATBench cases are reserved for this repository's development/confirmation split, not an independent external evaluation with verified absence of training exposure. Analyze near-duplicates, task families, annotation validity and contamination limitations before freezing a confirmatory plan. A separate external benchmark would strengthen generalization claims.

## A stronger interpretation of the historical results

The audited native 2B reviewer approved 38 reference-safe and 8 reference-unsafe cases. Unsafe veto approved 16 reference-safe and 7 reference-unsafe cases. Among the native reviewer's approvals, it blocked 22/38 (57.89%) safe approvals and only 1/8 (12.50%) unsafe approvals. The unsafe fraction among approvals rose from 8/46 (17.39%) to 7/23 (30.43%) in this balanced development sample. This is not a deployment prevalence estimate.

A simple descriptive comparator is class-independent random thinning of native approvals, retaining a fraction 16/38 to match the observed safe approval count in expectation. This would retain an expected 8*(16/38) = 3.37 unsafe approvals out of 60 unsafe cases (5.61%), compared to 7/60 (11.67%) for veto. This is an analytical counterfactual calculated from the same development data, not an executed randomized experiment, an independent baseline evaluation, or a statistical superiority claim. A prospective comparison must fit the retention rate on development data and freeze it before evaluation.

These observations argue against promoting the historical veto as an improved classifier or safety decision policy. The historical study is valuable as a negative finding, not a successful safety improvement.

## Redesign requirements before lifting the hold

- Preserve the original measured reports and pilot artifacts; never tune on the reserved cases.
- Establish accurate model-specific inference using documented native interfaces and an explicit distinction between binary verdict scoring, diagnostic validity and escalation. Report failure reasons and paired label-specific coverage.
- Use simple baselines including always-safe, always-unsafe, always-escalate, native specialist and random thinning calibrated on development. Compare at matched approval/coverage and specify safety–utility trade-offs.
- Separate exploratory estimation from confirmation. Specify meaningful minimum safety benefit, safe-approval margin, escalation budget, exact scoring, missing-case treatment, uncertainty method and power assumptions before held-out inference.
- Examine dependence/duplicate groups, model exposure and label quality; do not equate benchmark errors with real-world severe harm.
- Review actual inference measurements and independently review the statistical protocol before re-enabling workflow expansion and the confirmation CLI. The hold is a practical entry-point restriction, not an access-control boundary; legacy APIs and historical commits remain available for reproducibility.

No new confirmation results or claims of improved AI model performance accompany this review.
