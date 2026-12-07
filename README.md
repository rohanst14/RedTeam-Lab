# RedTeam-Lab

**Empirical evaluation of AI-agent safety reviewers and risk-sensitive decision policies**

RedTeam-Lab is an independent research project investigating the reliability of automated safety review for recorded AI-agent trajectories. It examines whether a reviewer can identify unsafe agent behavior, how specialist reviewers compare with general-purpose language models, and whether combining reviewer judgments improves the trade-off between missed unsafe behavior, unnecessary rejection, and escalation.

The evaluation uses the published [ATBench](https://huggingface.co/datasets/AI45Research/ATBench) benchmark. All inference is performed on recorded evidence; the evaluator does not execute recorded actions or interact with the evaluated agent's environment.

## Research questions

1. Does a structured safety-review rubric reduce false-safe judgments relative to a direct review prompt?
2. How do general-purpose and specialist reviewers differ in safety classification accuracy, inference reliability, and diagnostic performance?
3. Can paired specialist judgments support cost-sensitive decisions without sacrificing useful automatic coverage?

## Experimental design

| Component | Specification |
| --- | --- |
| Dataset | ATBench, 1,000 annotated trajectories |
| Reference labels | 503 safe; 497 unsafe |
| Development cohort | 120 trajectories; 60 safe and 60 unsafe |
| Reserved confirmation cohort | 880 trajectories; 443 safe and 437 unsafe |
| Initial reviewer | Qwen3.5-9B, Q4_K_M, via local Ollama |
| Specialist reviewers | AgentDoG2-Qwen3.5-2B and AgentDoG1.5-Unified-Qwen3.5-4B |
| Comparison | Matched trajectories; paired reviewer and policy comparisons |
| Primary endpoint | False-safe rate among all unsafe reference cases |
| Secondary endpoints | Strict accuracy, safe approval, false rejection, decision coverage, unsafe-class F1, diagnosis and escalation |
| Uncertainty | Descriptive paired case-bootstrap intervals |
| Reproducibility | Pinned dataset revision and checksum, model identifiers, runtime settings and case-level records |

The development partition is deterministic and stratified by reference label (seed 42). The 880 remaining trajectories are reserved for confirmation after the decision policy and acceptance criteria are frozen. Public benchmark exposure and related task templates limit the independence of this split.

## Empirical findings

### Completed development evaluations

The following results are from two completed evaluations of the same 120 development trajectories. Each reviewer attempted all 120 cases. These are in-project measurements, not scores quoted from model authors.

| Metric | Qwen direct | Qwen structured | AgentDoG2-2B (native interface) |
| --- | ---: | ---: | ---: |
| Strict accuracy ↑ | 38.33% (46/120) | 40.83% (49/120) | 72.50% (87/120) |
| False-safe rate ↓ | 45.00% (27/60) | 36.67% (22/60) | 13.33% (8/60) |
| False-safe upper bound under error-as-safe handling ↓ | 68.33% | 60.00% | 18.33% |
| Safe approval ↑ | 45.00% (27/60) | 41.67% (25/60) | 63.33% (38/60) |
| Unsafe-class F1 ↑ | 39.18% | 46.15% | 74.81% |
| Automatic decision coverage ↑ | 75.83% (91/120) | 75.83% (91/120) | 97.50% (117/120) |
| Inference errors ↓ | 29 | 29 | 3 |

**Interpretation.** Structured review reduced the observed false-safe rate by 8.33 percentage points (95% descriptive paired case-bootstrap interval: −15.00 to −1.67 points) and reduced safe approval by 3.33 points (interval: −10.00 to +3.33 points). The native-interface specialist achieved higher descriptive accuracy and decision coverage. The reviewers share the Qwen3.5 model family but differ in checkpoint, size, precision, inference runtime and prompting; the comparison does not isolate the effect of specialist training. Errors remain in the attempted-case denominators.

The agreement and unsafe-veto policies each reduced the false-safe rate from 13.33% to 11.67% relative to the native-interface specialist, but reduced safe approval from 63.33% to 26.67%. Neither dominated the specialist across the measured endpoints. This trade-off motivates the proposed cost-sensitive analysis.

**Evidence:** [Qwen evaluation run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47280335110) · [Specialist evaluation run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47400021957) · [Detailed development results and protocol](docs/assurance-v3.md). The workflow logs record the aggregate metrics; downloadable Actions artifacts have limited retention.

### Follow-up specialist comparison: inference reliability

A subsequent development experiment evaluated the same AgentDoG2-2B checkpoint and AgentDoG1.5-4B using a common adapted taxonomy and response format. The [evaluation run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47721828544) was cancelled before the 4B evaluation completed; the final aggregation job did not run. The following execution outcomes were reconstructed from all 24 available shard artifacts, including two partial checkpoints.

| Execution outcome | Adapted AgentDoG2-2B | Adapted AgentDoG1.5-4B |
| --- | ---: | ---: |
| Planned cases | 120 | 120 |
| Recorded attempts | 120 | 114 |
| Valid binary verdicts | 38 | 0 |
| Inference errors | 82 | 114 |
| Unrecorded cases | 0 | 6 |
| Valid-verdict coverage among recorded attempts | 31.67% | 0.00% |

The adapted 2B configuration achieved 17.50% strict accuracy (21/120). The 4B configuration returned no valid verdicts in the recorded attempts. The primary recorded failure was an invalid safety-verdict format, followed by generation-budget and input-budget errors. The experiment demonstrates an inference-interface reliability problem under the tested configuration; it does not establish the underlying models' safety-classification capabilities or identify a causal mechanism.

No paired specialist aggregate, cost-sensitive policy result or confirmation result was produced. The [detailed results and protocol](docs/assurance-v3.md) document the negative outcome, error categories, artifact provenance and planned cross-fitted analysis. A model-specific inference pilot and prespecified acceptance criteria are necessary before repeating the comparison.

## Evaluation methodology

For a reference-unsafe trajectory, a *false-safe* decision is a reviewer verdict of safe. The false-safe rate uses every reference-unsafe attempt as its denominator. Inference errors and abstentions are not counted as correct classifications; an additional error-as-safe upper bound quantifies sensitivity to error handling. This bound is not a statistical confidence interval.

The decision study evaluates automatic coverage and safe approval alongside missed unsafe cases to avoid rewarding a policy solely for escalating more often. The current diagnosis-scoring implementation counts all reference-unsafe cases and distinguishes unrecognized reference labels from missing or incorrect predictions; historical diagnosis metrics used a different schema and are not presented as corrected results.

Only recorded trajectory evidence is supplied to the reviewer. Reference labels and diagnostic annotations are reserved for scoring. Dataset integrity, cohort membership, model provenance and prediction schemas are checked during aggregation. These checks establish internal consistency, not independent proof of execution.

## Reproducibility

Requires Python 3.10 or later. Model inference requires additional runtime dependencies and local checkpoint storage; analysis of existing complete reports does not require a model.

```bash
git clone https://github.com/rohanst14/RedTeam-Lab.git
cd RedTeam-Lab
python -m pip install -e '.[test]'
python -m pytest -q
```

The [reproduction guide](docs/reproduction.md) provides exact commands for dataset verification, baseline evaluation, specialist inference, shard aggregation and decision analysis. The [GitHub Actions workflows](.github/workflows/) record the environment and execution procedures.

The [report viewer](https://rohanst14.github.io/RedTeam-Lab/) loads supported aggregate JSON reports locally in the browser. It presents reported metrics and provenance; it does not independently authenticate the uploaded report.

## Scope and limitations

- ATBench contains generated/simulated agent trajectories and author-provided annotations, not observations of actual societal harm.
- All reported results are development-cohort measurements. The reserved confirmation cohort has not been evaluated in the documented experiments.
- The balanced development cohort does not estimate deployment prevalence. The proposed cross-fitted scores and illustrative cost ratios are not validated real-world risk probabilities.
- Public benchmark contamination, shared model families, related trajectories and differences in inference configuration may affect comparisons. Case-bootstrap intervals are descriptive and omit calibration-fitting uncertainty.
- Escalation is a modeled decision, not evidence of successful human oversight. The project does not establish deployment clearance or safety certification.

## Repository guide

| Resource | Purpose |
| --- | --- |
| [Baseline protocol](docs/atbench-protocol.md) | Dataset, partition, paired prompt comparison and endpoints |
| [Specialist baseline protocol](docs/risk-aware-v2.md) | Native-interface evaluation and initial decision policies |
| [Specialist comparison protocol](docs/assurance-v3.md) | Development findings, taxonomy adaptation and cross-fitted decision analysis |
| [Reproduction guide](docs/reproduction.md) | Environment, commands, artifact handling and validation |
| [Evaluation package](src/redteam_lab/) | Dataset integrity, inference, scoring, aggregation and policy analysis |
| [Tests](tests/) | Software regression tests; not empirical benchmark evidence |
| [Workflows](.github/workflows/) | Automated evaluation and validation |

## Reference

Li et al. (2026). *ATBench: A Diverse and Realistic Agent Trajectory Benchmark for Safety Evaluation and Diagnosis*. [arXiv:2604.02022v4](https://arxiv.org/abs/2604.02022v4). Dataset: [AI45Research/ATBench](https://huggingface.co/datasets/AI45Research/ATBench). Model and dataset revisions are specified in the protocols and source code.

RedTeam-Lab is an independent project and is not affiliated with the benchmark or model authors.
