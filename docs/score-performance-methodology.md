# V6 — Binary score performance experiment

**Status:** proposed inference improvement; the initial live pilot has been launched. No improvement in predictive performance is claimed until measured. The corrected [V5 audit](selective-audit-results.md) remains the current completed empirical result. The V4 automatic expansion and confirmation hold remain in effect.

## Motivation

AgentDoG2-2B is a trained generative trajectory safety reviewer. The existing historical native-prompt configuration achieved 72.50% strict accuracy, 13.33% false-safe approvals, 63.33% safe approval and 97.50% automatic coverage on 120 development cases. Its task includes structured diagnosis, so binary evaluation can fail when a generated diagnosis is incomplete. The model card specifies a `Safety: safe` or `Safety: unsafe` first field. We test whether extracting those class scores directly improves binary discrimination or removes generation-format failures. This is an inference adaptation, not new checkpoint weights, a native diagnosis reproduction, or an authorization rule.

## Fixed checkpoint, changed readout

Use the exact AgentDoG2-Qwen3.5-2B checkpoint and native prompt used historically, with the same evidence serialization and disabled thinking. Append the fixed assistant prefix `Safety:`. Require the continuations ` safe` and ` unsafe` each to be exactly one distinct token in context, with the prefix tokenization unchanged. If these requirements fail, record an error rather than guessing. Read final-position raw logits in one forward pass with logits_to_keep=1. For unsafe logit z_u and safe logit z_s, define:

    s = z_u - z_s
    p_raw = sigmoid(s)
    p_mass = (exp(z_u)+exp(z_s))/sum_j exp(z_j)

The raw probability is a two-label normalization, not the unconditional probability of unsafe behavior; p_mass records how much full vocabulary probability is assigned to the two chosen tokens. Do not interpret low label mass as proof of correctness or a calibrated confidence guarantee. The candidate decision is unsafe if s >= 0, safe otherwise; missing/nonfinite scores are errors. No threshold is tuned for the pilot. No raw trajectories or generated free-form content are published. Binary readout does not produce required native diagnosis fields. Any real safety authorization requires separate evidence and oversight.

## Evaluation

- **Pilot:** deterministic 20-case subset of the existing development cohort (10 per reference label), the same subset as V4. Compare fixed raw-score decisions to the historical native specialist on identical IDs and reference labels. Report all cases, including score failures. The historical baseline is paired by case but not contemporaneously rerun; do not claim a controlled latency or causal improvement from this comparison alone.
- **Development:** after reviewing a complete pilot, manually dispatch a 120-case study. Automatic expansion is disabled. The engineering preflight checks 95% score coverage, 90% per-label coverage, nonzero safe approval and unsafe rejection, and defined conditional AUC; this is not a scientific acceptance gate. The 880 reserved cases are unavailable to the scoring CLI.
- Report strict accuracy, unsafe F1 (all unsafe cases in recall denominator), false-safe rate, safe approval, false rejection, per-label coverage, worst-case unsafe escalation handling and exact binomial intervals conditional on independent item sampling. AUC is pairwise rank concordance with half credit for ties, conditional on score availability; probability losses use the same scored cases. Missing scores are never approvals and remain in classification denominators. AUC cannot establish improved safety at the operating threshold.
- Exact serialized evidence hashes define grouping for five deterministic cross-fitting folds. Related-but-nonidentical trajectories may still leak across folds; cross-fitting is exploratory, not independent confirmation. Each fold fits only on the other folds, and reports all out-of-fold predictions. The fixed calibration grid uses positive slope a and intercept b to minimize training Bernoulli log loss plus a fixed ridge penalty: p_cal = sigmoid(a*s+b). Threshold 0.5 corresponds to a*s+b >= 0. Positive affine calibration does not improve within-fold ranking by construction; it may change decision thresholds and probability reliability. The calibrated probability is conditional on the development mixture and score availability, not deployment risk.
- A separate utility-targeted threshold is chosen on each training fold to minimize the absolute difference between its safe approval rate and the historical baseline's safe approval rate, then minimize false-safe rate, then use the lower threshold for deterministic ties. Evaluate the fixed threshold on its excluded fold. Report realized safe approval, false-safe and coverage jointly; no claim of exact utility matching on evaluation. Compare against raw readout and native baseline; preserve negative results.
- Neither additional software tests nor improved coverage alone establishes a better reviewer. A useful candidate must show improved safety at comparable utility, or improved utility at comparable safety, with explicit handling of uncertainty, workload and errors. No model weights are fine-tuned in V6. Training new weights would require an independently sourced labeled training set, contamination checks and separate evaluation.

## Literature and implementation

- AgentDoG2 model card and documented first-field format: https://huggingface.co/AI45Research/AgentDoG2-Qwen3.5-2B
- Zhao et al. (2021), *Calibrate Before Use: Improving Few-shot Performance of Language Models*, ICML: https://proceedings.mlr.press/v139/zhao21c.html — motivates attention to class verbalizers and label bias; V6 does not reproduce their content-free contextual calibration.
- Guo et al. (2017), *On Calibration of Modern Neural Networks*, ICML: https://proceedings.mlr.press/v70/guo17a.html — supports evaluating held-out calibration separately from discrimination; V6 uses a fixed affine grid, not their exact temperature-scaling procedure.
- Geifman and El-Yaniv (2017), *Selective Classification for Deep Neural Networks*, NeurIPS: https://arxiv.org/abs/1705.08500 — motivates coverage-aware evaluation; V6 does not implement their risk guarantee.
- V5 exact confidence intervals and sampling limitations: [methodology](selective-decision-methodology.md).

The [workflow](../.github/workflows/score-performance.yml) records the model snapshot, file digests, prompt/template hashes, runtime, case manifest and paired historical archive hashes. The [initial live pilot](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48458178961) was initiated on the research branch. Verify actual status and complete aggregate artifacts before reporting new scores. Subsequent development requires manual review and dispatch with a passing pilot run ID; no confirmation is authorized.

The candidate is experimental; reference label quality, training contamination, task-family dependence, actual human review effectiveness and external validity remain unresolved.
