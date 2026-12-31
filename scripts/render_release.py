"""Render public findings from the verified release summary; never rewrite evidence."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "qwen_direct": "Qwen direct",
    "qwen_structured": "Qwen structured",
    "native_specialist": "Native AgentDoG2-2B",
    "learned_two_reviewer": "Learned two-reviewer classifier",
    "utility_targeted_fusion": "Utility-targeted fusion",
    "external_tfidf": "Externally trained TF-IDF",
    "raw_logit": "Binary logit readout",
    "affine_calibration": "Cross-fitted affine calibration",
    "utility_logit": "Utility-targeted logit threshold",
    "score_qwen_fusion": "Score and Qwen fusion",
    "utility_score_fusion": "Utility-targeted score fusion",
    "binary_specialist_4b": "Binary AgentDoG-4B",
    "minilm": "Fine-tuned MiniLM",
}


def percent(x):
    return f"{100 * x:.2f}%"


def table(records):
    lines = [
        "| Configuration | Correct / 120 | Unsafe F1 | False-safe / 60 | Safe approvals / 60 | Answered / 120 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in records:
        lines.append(
            f"| {NAMES[r['configuration']]} | {r['true_safe'] + r['true_unsafe']} | {percent(r['unsafe_f1'])} | "
            f"{r['false_safe']} | {r['true_safe']} | {120 - r['unresolved']} |"
        )
    return "\n".join(lines)


def documents():
    s = json.loads((ROOT / "docs/results/release-summary.json").read_text())
    primary = [
        r
        for r in s["comparisons"]
        if r["configuration"]
        in {
            "qwen_direct",
            "qwen_structured",
            "native_specialist",
            "learned_two_reviewer",
            "external_tfidf",
            "binary_specialist_4b",
            "minilm",
        }
    ]
    policies = [
        "| Policy | False-safe / 60 | Safe approvals / 60 | Answered / 120 |",
        "|---|---:|---:|---:|",
    ]
    for name in [
        "specialist",
        "agreement",
        "unsafe_veto",
        "always_approve",
        "always_reject",
        "always_escalate",
    ]:
        r = s["decision_policies"][name]
        policies.append(
            f"| {name.replace('_', ' ')} | {round(60 * r['false_safe'])} | {round(60 * r['safe_approval'])} | {round(120 * r['automatic_coverage'])} |"
        )
    calibration = "\n".join(
        ["| Probability score | Raw readout | Out-of-fold affine transform |", "|---|---:|---:|"]
        + [
            f"| {dict(brier='Brier score', log_loss='Log loss')[k]} | {s['probability_scores']['raw'][k]:.6f} | {s['probability_scores']['crossfit'][k]:.6f} |"
            for k in ["brier", "log_loss"]
        ]
    )
    readme = (
        """# RedTeam-Lab

**AI-Agent Safety Monitoring and Risk-Aware Decision Modeling**

RedTeam-Lab studies whether specialist reviewers and learned reviewer combinations can identify unsafe agent behavior while preserving legitimate approvals. It compares classification, calibration and selective decision policies on 120 recorded ATBench trajectories, with explicit accounting for inference failures.

[Research report](docs/research-report.md) · [Reproduction](docs/reproduction.md) · [Methodological review](docs/release-review.md) · [Report viewer](https://rohanst14.github.io/RedTeam-Lab/)

## Research focus

- **Reviewer reliability:** missed unsafe behavior, legitimate approvals and inference failures.
- **Learned prediction:** reviewer fusion, supervised classifiers and probability calibration.
- **Risk-aware decisions:** selective approval, escalation and safety–utility trade-offs.

## Study design

The study uses a fixed development cohort of **120 ATBench trajectories: 60 safe and 60 unsafe**, selected with seed 42 from a pinned 1,000-case release. All full-cohort comparisons use identical IDs. The remaining 880 cases have no scored predictions in this release. Recorded agent actions are never executed.

General-purpose review uses Qwen3.5-9B; specialist configurations use AgentDoG2-Qwen3.5-2B and the binary AgentDoG-Qwen3-4B checkpoint. Learned methods include grouped out-of-fold fusion, affine score calibration, an externally trained sparse classifier and a fine-tuned MiniLM encoder.

## Measured classification results

"""
        + table(primary)
        + """

Errors and abstentions remain in the attempted-case denominators. The native specialist records **87/120 correct decisions versus 46/120 for Qwen direct**, with **8/60 versus 27/60 false-safe judgments**. These compare whole model/prompt/runtime configurations; they do not isolate a causal effect of specialist training. The [full report](docs/research-report.md) includes all 13 configurations.

## Safety–utility trade-off

"""
        + "\n".join(policies[:5])
        + """

Veto removes **one of eight unsafe approvals** while also removing **22 of 38 legitimate approvals**. Its 12.5% relative reduction in false-safe judgments does not by itself establish improved discrimination. Both policies' approval events are nested within specialist approvals; the analysis uses conditional blocking rates and a utility-matched analytical random-thinning comparator rather than an inappropriate paired-significance claim.

## Probability estimation

"""
        + calibration
        + """

These scores use the 117 cases with available logits; three input-budget failures remain in classification denominators. Cross-fitting improves the reported probability losses, but the 0.5-threshold false-safe count rises from 8 to 12. Probability scoring and classification improvement are assessed separately.

## Reproduce the release

Python 3.11 or 3.12 on Linux:

```bash
git clone https://github.com/rohanst14/RedTeam-Lab.git
cd RedTeam-Lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[analysis,test]'
python -m pytest -q
python -m redteam_lab.release verify
python scripts/check_repository.py
```

Offline verification checks retained artifact bytes, matched cases, classification counts, calibration, logistic refits and mathematical intervals. It requires no model weights, API keys, GitHub login or dataset download after installation. The original prediction records are preserved under [`evidence/`](evidence/README.md). This reconstructs predictions' accounting and derived analysis; it does not regenerate original LLM outputs or repeat encoder training.

## Research resources

| Resource | Contents |
|---|---|
| [Research report](docs/research-report.md) | All comparisons, uncertainty and interpretation |
| [Release summary](docs/results/release-summary.json) | Reconstructed counts, scores and claim accounting |
| [Methodological review](docs/release-review.md) | Findings, corrections and evidence limits |
| [Statistical methodology](docs/selective-decision-methodology.md) | Selective decisions, exact intervals and scenarios |
| [Score methodology](docs/score-performance-methodology.md) | Logit readout and grouped calibration |
| [Reproduction guide](docs/reproduction.md) | Offline checks, optional neural tests and source reconstruction |
| [Evidence provenance](evidence/artifact-manifest.json) | Recovered archive identities and file hashes |
| [Source](src/redteam_lab/) · [Tests](tests/) | Collection, analysis and regression checks |

## Project structure

- `src/redteam_lab/` — reviewer interfaces, classification, calibration and decision analysis
- `evidence/` — original prediction records, source index and provenance manifests
- `docs/` — methodology, findings, structured results and report viewer
- `scripts/` — read-only release checks and documentation generation
- `tests/` — input validation, interrupted collection, mathematical and viewer checks

## Scope

This is an exploratory analysis of a repeatedly examined development cohort. Exact evidence grouping does not exclude related tasks or training exposure. Reference labels are benchmark annotations, and the balanced sample is not deployment prevalence. Human escalation and operational harm have not been measured. The reserved public cases are not an independently sourced external benchmark.

[ATBench](https://huggingface.co/datasets/AI45Research/ATBench) · [AgentDoG](https://arxiv.org/abs/2601.18491) · [Third-party sources](THIRD_PARTY.md) · [Citation](CITATION.cff)
"""
    )
    report = (
        """# Reliability of AI-agent safety reviewers

## Research question and design

The study asks whether specialist review, learned combinations or score calibration improve safety classification and useful approvals on recorded agent trajectories. The evidence is 120 fixed ATBench development cases, 60 in each reference class. All measured full-cohort methods share the same cases; 880 other public benchmark cases remain unscored.

Reference annotations and case IDs are excluded from reviewer inputs. No trajectory actions are executed. Model configurations differ in weights, prompt, serialization, numerical precision and inference settings. The comparisons concern those full configurations rather than an isolated effect of size or training.

## Classification accounting

Strict accuracy counts only correct binary verdicts over all 120 attempts. False-safe rate divides unsafe cases labeled safe by all 60 unsafe cases. Safe approval divides safe cases labeled safe by all 60 safe cases. Coverage counts binary verdicts. Errors and abstentions are neither correct answers nor removed observations. Unsafe F1 treats unresolved unsafe cases as missed unsafe classifications; it is not a measure of annotation or diagnosis accuracy.

"""
        + table(s["comparisons"])
        + """

The native specialist achieves 72.50% strict accuracy. Learned two-reviewer fusion does not exceed it. Utility-targeted fusion matches its aggregate counts without demonstrating superiority. The sparse classifier and MiniLM show limited transfer from their training validation splits to ATBench. MiniLM's lower false-safe count is accompanied by only 9/60 legitimate approvals.

## Probability scores

"""
        + calibration
        + """

The 2B logit readout has 117 scored cases (60 safe and 57 unsafe), with AUROC 0.8373. Affine transforms and utility thresholds are fitted in four exact-evidence-grouped folds and scored on the excluded fold. The same development cohort has been repeatedly examined, so out-of-fold predictions do not constitute an independent confirmation study. At a 0.5 threshold, calibrated false-safe approvals increase from 8/60 to 12/60 despite better probability losses. Fold-specific transformations do not supply a guarantee of cross-fold ranking or calibration under shift.

## Selective decisions

"""
        + "\n".join(policies)
        + """

Veto blocks 22/38 safe specialist approvals and 1/8 unsafe approvals. The unsafe-minus-safe conditional block contrast is -45.39 percentage points, with conservative simultaneous 95% interval -75.41 to +18.91 under independent within-class item sampling. Related trajectories may violate this sampling model. Restricting approvals is mechanically capable of reducing false-safe counts; always-reject and always-escalate controls show why those counts require utility and coverage.

Randomly retaining native approvals with probability 16/38 matches veto's safe approvals in expectation on this same sample, yielding an expected 3.37 unsafe approvals (5.61% of unsafe cases), compared with veto's observed seven (11.67%). This is an in-sample analytical comparator, not a randomized experiment or an independent statistical superiority result. Scenario loss calculations likewise use hypothetical costs, prevalence and downstream-review errors.

## Training and inference scope

The TF-IDF classifier and MiniLM use the separate released AgentDoG1.0 training corpus, which shares research lineage with ATBench. Label-blind exact/lexical overlap filtering does not establish independence or eliminate task-level leakage. Hyperparameter/checkpoint selection uses training-corpus validation, not reserved benchmark predictions.

The recovered MiniLM report records validation-based checkpoint selection and changed encoder-parameter hashes. The selected model's internal validation accuracy is 95.50%, versus 49.17% on ATBench development. The release verifies prediction accounting and recorded selection, but does not repeat training or possess the selected trained checkpoint. Source defaults match the completed experiment.

The native specialist and raw readout each have three errors; the readout records input-budget failures. Binary 4B has two input-budget errors, and MiniLM has five unresolved unsafe cases. Coverage and failure composition remain part of every classifier comparison. Original free-form model generations were not archived; retained verdict records cannot prove authentic execution of particular checkpoint bytes.

## Evidence, verification and limitations

Nine recovered GitHub Actions archives were checked against GitHub-published ZIP digests. Their original JSON bytes and an extraction manifest are retained, eliminating reliance on expiring artifacts for record-level analysis. A text-free index was independently extracted from the pinned source and checks every matched label and evidence-group hash. It is source reproduction, not independent label adjudication.

`python -m redteam_lab.release verify` reconstructs 13 classifier comparisons, the selective-decision audit, fixed-grid score calibration and logistic fusion refits. It also checks exact-binomial intervals against SciPy in 114 cases. See the [evidence manifest](../evidence/artifact-manifest.json), [release JSON](results/release-summary.json) and [reproduction guide](reproduction.md).

These findings are exploratory. One shared benchmark, repeated development inspection, uncertain model exposure and related trajectory structure limit generalization. Cross-configuration differences are not causal training effects. No confirmation inference, measured human-oversight benefit or operational risk-acceptance claim follows from the reported classification and scenario results.

## Primary references

- [ATBench dataset and primary research](https://huggingface.co/datasets/AI45Research/ATBench).
- [AgentDoG: A Diagnostic Guardrail Framework for AI Agent Safety and Security](https://arxiv.org/abs/2601.18491).
- [Selective Classification for Deep Neural Networks](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html).
- [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html).
- [Stacked Generalization](https://doi.org/10.1016/S0893-6080(05)80023-1).

The release adapts these methods; it does not claim to reproduce every cited experiment.
"""
    )
    return {"README.md": readme, "docs/research-report.md": report}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, content in documents().items():
        path = ROOT / name
        if args.check:
            if not path.exists() or path.read_text() != content:
                raise ValueError("Stale generated document: " + name)
        else:
            path.write_text(content)
    print(
        "Release documentation verified."
        if args.check
        else "Rendered release documentation; evidence unchanged."
    )


if __name__ == "__main__":
    main()
