# Specialist baseline and decision-policy analysis

This study extends the [paired prompt baseline](atbench-protocol.md) using a specialist reviewer and joint decision policies on the same development cohort.

## Specialist configuration

The [AgentDoG2-Qwen3.5-2B checkpoint](https://huggingface.co/AI45Research/AgentDoG2-Qwen3.5-2B) is pinned at revision `efb0f4ab6f1052f0637a8dea27f72b97fb583efb` (Apache-2.0). The evaluation uses its native prompt and chat template with evidence-only trajectory serialization, BF16 CPU inference, exact token counting and atomic case checkpoints across 12 ten-case shards.

The benchmark authors report 80.3% ATBench accuracy and 81.7% unsafe F1 in their model card. Those figures provide external context; this project uses its own development partition and inference implementation.

The [completed evaluation](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47400021957) provides the specialist results summarized in the [README](../README.md#development-results).

## Joint decision policies

The structured Qwen and specialist verdicts are paired by case ID. Agreement produces a binary verdict only when the two reviewers agree. Unsafe veto rejects when either reviewer returns unsafe, approves when both return safe and escalates otherwise.

| Policy | Strict accuracy | False-safe rate | Safe approval | Automatic coverage |
| --- | ---: | ---: | ---: | ---: |
| Agreement | 33.33% | 11.67% | 26.67% | 43.33% |
| Unsafe veto | 54.17% | 11.67% | 26.67% | 90.83% |

These results are derived from the two completed baseline aggregates using [decision.py](../src/redteam_lab/decision.py). The policies reduce false-safe judgments relative to the specialist baseline, with a corresponding reduction in safe-case approval. The comparison illustrates why decision coverage and utility are reported alongside safety endpoints.

## Calibration exploration

A deterministic stratified split assigns 60 development cases to calibration and 60 to internal evaluation. For each joint-verdict group, the estimated unsafe fraction is (unsafe count + 1) / (group size + 2), with at least five calibration cases required.

The threshold policy approves at estimates ≤ 0.20, rejects at estimates ≥ 0.80 and escalates otherwise. Nonbinary inputs and groups with insufficient support escalate. The analysis also reports the prespecified symmetric threshold grid (0.05, 0.10, 0.20, 0.30 and 0.40), rather than selecting a threshold retrospectively.

These estimates describe the development mixture. A future confirmation evaluation requires a frozen decision policy and acceptance criteria; the exploratory split does not constitute that evaluation.

## Evidence and reproduction

- [Qwen aggregate](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47280335110/artifacts/15883197924)
- [Specialist aggregate](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47400021957/artifacts/15883385035)
- [Specialist workflow](../.github/workflows/specialist.yml)
- [Reproduction guide](reproduction.md#historical-baselines-and-decision-analysis)

The [specialist interface study](assurance-v3.md) extends this design to diagnosis and cost-sensitive policies using two specialist checkpoints.
