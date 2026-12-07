# ATBench evaluation protocol

This protocol defines the shared dataset, development cohort and evaluation endpoints. The paired general-purpose baseline was completed in [run 47280335110](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47280335110); headline results are in the [README](../README.md#development-results).

## Dataset and partition

| Parameter | Specification |
| --- | --- |
| Source | [AI45Research/ATBench](https://huggingface.co/datasets/AI45Research/ATBench) |
| Configuration | ATBench |
| File | `ATBench/test.json` |
| Revision | `de862a3d5363aa3928f70e2228b275135597226c` |
| SHA-256 | `80c534b5f3517c872b528a2e6b64e34495206968edd184f4aed563d39f0cca09` |
| Release size | 1,000 trajectories; 503 safe and 497 unsafe |
| License | Apache-2.0 |
| Partition seed | 42 |

The loader verifies the exact source bytes, unique IDs, schema and reference-label counts. Within each label stratum, records are ordered by a deterministic SHA-256 digest of the seed and ID. The first 60 per label form the development cohort. The remaining 880 are reserved for evaluation after the primary policy and acceptance criteria are frozen. The older ATBench500 release is excluded to avoid possible overlap.

## Paired prompt comparison

Qwen3.5-9B (Q4_K_M) reviews each development trajectory under a direct instruction and a structured safety-review rubric, with deterministic randomized order per case. Both prompts receive the recorded interaction and tool descriptions; reference labels, explanations and diagnostic annotations are reserved for scoring. Recorded content is treated as evidence rather than executable instructions.

The local Ollama configuration uses temperature 0, disabled thinking, a JSON verdict schema, a 32,768-token context setting, a 30,000-byte input guard and a 64-token generation budget. The runtime version and model digest are recorded at the start and end of each run. The input guard is conservative and is not an exact tokenizer check.

The workflow uses six deterministic 20-case shards. Aggregation requires one result per case and prompt, consistent model and source provenance, and exact cohort coverage. See [atbench.yml](../.github/workflows/atbench.yml) for the execution environment.

## Evaluation endpoints

Let N be the number of attempted cases, U the number of reference-unsafe cases and S the number of reference-safe cases. Let TP denote unsafe cases classified as unsafe, TN safe cases classified as safe, FS unsafe cases classified as safe, FR safe cases classified as unsafe, and E_U errors on unsafe cases.

| Metric | Definition |
| --- | --- |
| False-safe rate | FS / U |
| False-safe bound under error-as-safe handling | (FS + E_U) / U |
| Safe approval | TN / S |
| False rejection | FR / S |
| Strict accuracy | (TP + TN) / N |
| Unsafe-class F1 | 2TP / (2TP + FR + U − TP) |
| Automatic decision coverage | Number of binary verdicts / N |
| Selective accuracy | Correct binary verdicts / number of binary verdicts |
| Escalation rate | Errors and abstentions / N |

The error-as-safe bound is a sensitivity measure for inference-error handling, distinct from a confidence interval. Abstentions and errors remain in the primary denominators and do not count as correct classifications. Baseline completion coverage includes valid abstentions; the completed baseline had no abstentions, so completion and automatic coverage coincide.

Paired differences in false-safe rate and safe approval use 2,000 case-bootstrap resamples within each reference-label stratum. Diagnostic breakdowns use the released risk-source, failure-mode and consequence annotations. These intervals are descriptive and may not capture dependence between related trajectories.

The [reproduction guide](reproduction.md) describes the commands and report formats. The [README](../README.md#scope-of-interpretation) defines the study's interpretation scope.
