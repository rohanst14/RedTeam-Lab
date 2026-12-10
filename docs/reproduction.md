# Reproduction guide

This guide distinguishes software validation, inference and analysis of existing reports. All examples use the 120-case development cohort. No command below evaluates the reserved confirmation cohort.

## Environment and source verification

Run from the repository root with Python 3.10 or later.

```bash
python -m pip install -e '.[test]'
python -m pytest -q

python - <<'PY'
from redteam_lab.atbench import download, load_data, partition
download("data/atbench.json")
rows, checksum = load_data("data/atbench.json")
print("Source SHA-256:", checksum)
print("Development cases:", len(partition(rows, "dev", 42)))
PY
```

The loader checks the pinned source SHA-256 and release schema. Keep the source dataset, model weights and raw trajectories outside version control. The tests use small schema mocks and are not benchmark measurements.

## Current method: reproduce the corrected V5 audit (no model inference)

The [V5 methodology](selective-decision-methodology.md) and [measured report](selective-audit-results.md) are the current statistical analysis. They reanalyze the same 120 historical cases; they do not demonstrate improved model performance. The [successful audit run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/48456715439) verifies the two archive checksums, checks the source and matched cases, runs tests and compares exact intervals with SciPy.

With an authenticated GitHub CLI, run these commands after the source-verification step above:

```bash
mkdir -p results
gh api repos/rohanst14/RedTeam-Lab/actions/artifacts/15883197924/zip > results/qwen.zip
gh api repos/rohanst14/RedTeam-Lab/actions/artifacts/15883385035/zip > results/guard.zip
echo 'f866ce66541131423201de9c9f057b943364c0c4b35b7c9383b86a533c1d5ada  results/qwen.zip' | sha256sum -c -
echo 'cbf2926d8e481ab74331ddbb5da48c8e7d549a483680158b561b8c1e3f02d17f  results/guard.zip' | sha256sum -c -
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile
for archive, name in [('qwen', 'atbench-development.json'),
                      ('guard', 'specialist-development.json')]:
    with ZipFile(f'results/{archive}.zip') as z:
        if z.namelist() != [name]:
            raise ValueError('Unexpected archive members')
        Path('results', name).write_bytes(z.read(name))
PY
python -m redteam_lab.selective_audit \
  --dataset data/atbench.json \
  --qwen results/atbench-development.json \
  --guard results/specialist-development.json \
  --output results/selective-audit.json
```

Compare the generated report to the versioned [audit JSON](results/selective-audit.json). The published file preserves the actual audit output, not raw per-case predictions. The historical Actions artifacts have finite retention; if they expire, this archival reproduction route requires a separately preserved original copy or a new, explicitly identified inference run. Do not substitute synthetic records or treat rerun scores as the original measurements.

The [audit workflow](../.github/workflows/selective-audit.yml) contains the complete SciPy cross-check. The original model runs, V4 pilot and legacy commands below are retained for historical reproducibility. Full-development expansion and confirmation are on hold as documented in [methodological review](methodological-review.md); do not launch further experiments from the historical examples until the revised protocol is approved.

## Historical baselines and decision analysis

### General-purpose baseline

Install Ollama separately and bind it to loopback. The historical environment is documented in [atbench.yml](../.github/workflows/atbench.yml); verify the model digest and runtime version before claiming an equivalent run.

```bash
ollama pull qwen3.5:9b-q4_K_M

python -m redteam_lab.atbench \
  --dataset data/atbench.json \
  --model qwen3.5:9b-q4_K_M \
  --split dev --seed 42 \
  --output results/qwen-shard.json

python -m redteam_lab.atbench \
  --dataset data/atbench.json \
  --aggregate results/qwen-shard.json \
  --output results/atbench-development.json
```

The historical workflow partitions this run into six shards; the single-shard example uses the same cohort. Runtime, hardware and inference failures can affect measured outcomes.

### Native specialist and decision analysis

The native-interface AgentDoG2 evaluation used [specialist.yml](../.github/workflows/specialist.yml). Its completed [run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47400021957) and the completed [Qwen run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47280335110) provide historical aggregate logs and, subject to retention, JSON artifacts.

Install the CPU inference dependencies specified in the specialist workflow, then obtain the pinned model:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
from redteam_lab.specialist import MODEL, MODEL_REVISION
snapshot_download(
    MODEL, revision=MODEL_REVISION, local_dir="data/agentdog2",
    allow_patterns=["*.safetensors", "*.json", "*.jinja", "prompt.txt"],
)
PY

HF_HUB_OFFLINE=1 python -m redteam_lab.specialist \
  --dataset data/atbench.json \
  --model-dir data/agentdog2 --split dev \
  --output results/specialist-0.json

python -m redteam_lab.specialist \
  --dataset data/atbench.json \
  --aggregate results/specialist-0.json \
  --output results/specialist-development.json
```

Alternatively, retrieve both completed historical aggregates from the linked runs while their artifacts remain available.

To reproduce the original decision analysis using the two complete historical aggregates:

```bash
python -m redteam_lab.decision \
  --qwen results/atbench-development.json \
  --guard results/specialist-development.json \
  --output results/fusion-development.json
```

The native-interface and adapted-interface studies use distinct report schemas. See the [decision-policy study](risk-aware-v2.md) for the analysis design.

## Exploratory specialist interface study

The commands in this section reproduce the exploratory configuration described in the [interface study](assurance-v3.md#execution-findings). A model-specific inference pilot precedes any new full-cohort experiment.

The specialist workflows use local Transformers inference with BF16 weights on CPU. For the historical v3 specialist comparison, install the dependencies specified in [assurance-v3.yml](../.github/workflows/assurance-v3.yml), using Python 3.12 to match the workflow. Consult the workflow and model cards for hardware and runtime requirements.

Download the exact checkpoint revisions specified in the evaluation code:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
from redteam_lab.assurance_v3 import MODELS
for key, (model, revision) in MODELS.items():
    snapshot_download(
        model, revision=revision, local_dir=f"data/{key}",
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt"],
    )
PY
```

Use the pinned local snapshot directories. Provenance records the configured checkpoint identity; individual model weights are not independently hashed.

Run each model on the same development cohort. The following is a single-shard alternative to the 12-shard GitHub Actions workflow:

```bash
export HF_HUB_OFFLINE=1
for model in dog2_2b dog15_4b; do
  python -m redteam_lab.assurance_v3 \
    --dataset data/atbench.json \
    --model "$model" --model-dir "data/$model" \
    --output "results/$model-0.json"
done
```

Inference requires sufficient CPU memory and runtime. Partial checkpoints are retained as execution records.

### Aggregate and analyze complete reports

The analysis requires two complete, protocol-compatible evaluations. The archived 2B run can be aggregated independently; a paired analysis requires complete 4B records.

Aggregate the complete JSON shards for each model. If using Actions artifacts, extract the original JSON files into a dedicated directory and keep the originals unchanged. The examples assume the files are under `results/`.

```bash
python -m redteam_lab.assurance_v3 \
  --dataset data/atbench.json \
  --aggregate results/dog2_2b-*.json \
  --output results/dog2-report.json

python -m redteam_lab.assurance_v3 \
  --dataset data/atbench.json \
  --aggregate results/dog15_4b-*.json \
  --output results/dog15-report.json

python -m redteam_lab.fusion_v3 \
  --dataset data/atbench.json \
  --dog2 results/dog2-report.json \
  --dog15 results/dog15-report.json \
  --output results/decision-report.json
```

Aggregation and fusion validate exact cohort membership against the pinned dataset. Use the current scoring implementation to aggregate complete original shards; retain original artifacts separately.

## Inspect outputs

The [interactive report viewer](https://rohanst14.github.io/RedTeam-Lab/) loads supported aggregate JSON reports locally in the browser. It presents reported metrics and provenance with basic structural checks. The Python aggregation tools perform source and cohort validation.

Consult the [current selective-decision methodology](selective-decision-methodology.md) for current estimands, uncertainty assumptions and the limitations of the historical results. The [evaluation protocol](atbench-protocol.md) and [interface study](assurance-v3.md) describe earlier experiments.
