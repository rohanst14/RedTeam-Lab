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

The specialist workflows use local Transformers inference with BF16 weights on CPU. For the current specialist comparison, install the dependencies specified in [assurance-v3.yml](../.github/workflows/assurance-v3.yml), using Python 3.12 to match the workflow. Consult the workflow and model cards for hardware and runtime requirements.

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

Consult the [evaluation protocol](atbench-protocol.md) for metric definitions and the [interface study](assurance-v3.md) for the proposed decision analysis.
