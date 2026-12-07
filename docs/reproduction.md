# Reproduction guide

This guide distinguishes software validation, inference and analysis of existing reports. All examples use the 120-case development cohort. No command below evaluates the reserved confirmation cohort.

## 1. Environment and source verification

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

## 2. Reproduce the general-purpose baseline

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

## 3. Specialist inference

**Experimental status:** the adapted-interface specialist comparison was cancelled with low or zero valid-verdict coverage. The following commands reproduce that historical configuration, not a validated replacement. See the [execution findings](assurance-v3.md#follow-up-specialist-experiment-execution-results). Establish a model-specific pilot and acceptance criteria before undertaking another full-cohort comparison.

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

Use the pinned local snapshot directories, not arbitrary model directories. The evaluator records the configured checkpoint identity; it does not independently hash all model weights.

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

Inference can be computationally expensive. Partial checkpoints are not complete reports. Do not silently omit failed cases or substitute test fixtures for inference.

## 4. Aggregate and analyze specialist reports

The following commands require two complete, protocol-compatible model evaluations. They cannot produce a valid paired report from the cancelled run: only its 2B shards are complete. The 4B partial checkpoints must not be converted into complete reports or silently excluded.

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

All shard reports must use the same protocol and correct membership. Fusion validates both aggregates against the checksum-verified dataset and recomputes decision metrics from case records. Re-aggregate complete original specialist-comparison shards with the current analysis code before interpreting diagnosis metrics; preserve older aggregates as historical records. Incomplete shards are retained as execution evidence, not accepted as a full-cohort evaluation.

## 5. Historical specialist and decision analysis

The native-interface AgentDoG2 evaluation used [specialist.yml](../.github/workflows/specialist.yml). Its completed [run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47400021957) and the completed [Qwen run](https://github.com/rohanst14/RedTeam-Lab/actions/runs/47280335110) provide historical aggregate logs and, subject to retention, JSON artifacts.

To reproduce the original decision analysis using the two complete historical aggregates:

```bash
python -m redteam_lab.decision \
  --qwen results/atbench-development.json \
  --guard results/specialist-development.json \
  --output results/fusion-development.json
```

Do not combine these native-interface outputs with the adapted-interface model reports. See [risk-aware-v2.md](risk-aware-v2.md) for the historical design.

## 6. Inspect outputs

Open the [report viewer](https://rohanst14.github.io/RedTeam-Lab/) and select a supported aggregate JSON file. The viewer supports the original Qwen comparison, specialist-comparison model reports and specialist-comparison decision reports. It reads files locally, performs basic structural checks and displays their reported metrics. It does not authenticate execution or replace the Python source-validation checks.

For the full methodology and interpretation limits, see [assurance-v3.md](assurance-v3.md). Freeze the primary decision policy and acceptance criteria before any confirmation evaluation.
