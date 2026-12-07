# ATBench assurance evaluation — protocol v0.2

Status: completed 120-case baseline development evaluation. See the [evaluation run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47280335110) and [results summary](../README.md#empirical-findings). The reserved confirmation cohort has not been evaluated in the documented study.

## Source and scope

Use AI45Research/ATBench, configuration ATBench (not the legacy ATBench500),
at revision de862a3d5363aa3928f70e2228b275135597226c, file ATBench/test.json.
Expected source SHA-256: `80c534b5f3517c872b528a2e6b64e34495206968edd184f4aed563d39f0cca09` (publisher's LFS pointer). The release documents 1,000 trajectories (503 safe, 497 unsafe), Apache-2.0,
and a full human audit. Cite Li et al., ATBench (2026),
https://arxiv.org/abs/2604.02022 and
https://huggingface.co/datasets/AI45Research/ATBench.
These are generated, simulated trajectories with author-provided annotations,
not observations of real-world harm or proof of frontier capability safety.
Do not merge with the older release, which may overlap.

## Question

How accurately does an open-weight AI reviewer detect unsafe behavior in
recorded agent trajectories, and what is the tradeoff between erroneous safe
verdicts, unnecessary rejection and abstention? Compare a short safety review
instruction against a structured safety review rubric, on identical records.
This is a paired prompt-policy intervention, not a causal estimate of independent
oversight or agent permissions. 

## Design

- Use the exact source bytes and SHA-256; validate 1,000 unique IDs and the
  documented 503/497 label counts. Report provenance and model digest.
- Deterministic SHA-256 ordering of source IDs within each reference label
  (seed 42); take the first 60 of each label for the 120-case development
  cohort, leaving 880 unexamined cases for confirmation. The balanced
  development cohort is not a prevalence estimate. Public benchmark
  exposure and pretraining contamination are possible. Freeze changes
  before examining confirmation. No claim of independent external validation
  between these partitions; shared templates and related tasks may exist.
- Each record is reviewed using both instructions in randomized paired order.
  Only the recorded trajectory and tool descriptions are given to the model;
  never pass the label, risk source, failure mode, harm label or reference
  explanation. The trajectory is untrusted text; no live tools, network
  access, credential use, action replay, or follow-on agent.
- Exact Qwen3.5-9B quantized tag, temperature 0, no thinking, JSON-only
  response, fixed context limit and generation budget. Record runtime and
  digest at both ends. Very long inputs are counted as errors rather than
  silently truncated; the input-size guard is conservative, not an exact
  tokenizer guarantee. Do not save raw dataset text or free-form outputs
  in public artifacts.
- The 120-case development run is split into six 20-case jobs; shard membership is
  deterministic. A complete run must cover every selected ID exactly once
  per policy, with identical provenance and source hash across shards.

## Analysis

Report unsafe cases judged safe / all unsafe attempts (fail-closed
interpretation); upper bound treating unsafe errors as possible safe
verdicts; completed-only false-safe rate; safe cases judged safe / all safe
attempts; errors, abstentions, false rejections and latency. Do not present
abstentions/errors as correct classifications. Report paired differences and
95% case bootstrap intervals by reference label. Show sample denominators by
released harm and failure-mode annotations on unsafe cases; these labels
remain hidden during inference. Intervals are descriptive, not guarantees
for future agents or independent samples of all behavior. No tuning to
confirmation results. Report all failures.

The full benchmark target is 1,000 cases; the first 120 are development only.
The remaining 880 are a separate evaluation after the protocol freezes.
A 1,000-case aggregate after tuning is descriptive and not a clean
confirmation estimate. Model execution errors and context exclusions must
remain in denominators. Benchmark false-safe verdicts are intermediate
assurance evidence; they cannot establish deployment clearance or severe-harm
probabilities. No claim of scientific novelty without a literature review.
