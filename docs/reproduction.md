# Reproduction guide

## Offline verification

Use Python 3.11 or 3.12 on Linux. From a full repository checkout:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[analysis,test]'
python -m pytest -q
python -m redteam_lab.release verify
python scripts/check_repository.py
```

The release verifier reads permanent prediction records under `evidence/`, checks
file hashes and exact development membership, independently reconstructs all 13
classification comparisons, refits the score calibration and logistic heads, and
compares the derived values with the released summaries. Numeric fit parameters
use explicit tolerance; predictions and case membership must agree exactly.
It also reconstructs the selective audit and checks 114 exact intervals against SciPy.
No model weights, credentials, dataset download or new inference are required.

This is prediction-record and analysis reproduction. The original free-form LLM
outputs and selected MiniLM weights were not retained in the source repository;
verification does not regenerate those outputs, reauthenticate old checkpoint
execution or repeat encoder training. Original archives were checked against
GitHub-published ZIP SHA-256 digests before their JSON bytes were extracted. The
[artifact manifest](../evidence/artifact-manifest.json) records that provenance.

## Optional neural implementation tests

The base test run skips two tests when PyTorch/Transformers are absent. To exercise
the small, locally initialized BERT gradient and padding tests as well:

```bash
python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==5.2.0
python -m pytest -q
```

These tests require no pretrained checkpoint or benchmark inference. CI runs both
standard analysis validation and a Python 3.12 job with the neural dependencies.
They verify implementation mechanics, not the archived training experiment.

## Verify against the original benchmark

The retained source index contains development IDs, labels, diagnostic categories
and evidence hashes, without trajectory text. To independently reconstruct it:

```bash
python - <<'PY'
from redteam_lab.atbench import download
download('data/atbench.json')
PY
python -m redteam_lab.release verify --dataset data/atbench.json
```

The loader verifies the exact published source SHA-256 and schema before checking
the text-free extraction. Downloading the public source does not score the 880
reserved trajectories. Reference-label reproduction does not independently
adjudicate the source annotations or establish absence of model training exposure.

## New inference or training

New experiments are separate from reproduction of the retained records. Model IDs,
immutable revisions, prompts, token budgets and runtimes are recorded in the
[baseline protocol](atbench-protocol.md), [score methodology](score-performance-methodology.md)
and original artifacts. Inference requires the specified native libraries, local
checkpoint files and sufficient CPU memory. Changed model/prompt/runtime settings
constitute a new configuration and must use a new output directory.

The [archived workflows](history/README.md) record prior inference environments.
They are documentation rather than active default-branch workflows. New evaluation
should retain attempted-call records and raw outputs where permitted, exact model
file hashes, failure categories and a prespecified comparison. Historical aggregate
records cannot supply missing raw generations retroactively.

The shared diagnostic-interface expansion and legacy confirmation criteria remain
unsupported. Their entry points reject new runs. The current release is a completed
development study; it does not start or report a reserved-cohort confirmation.

## Documentation

```bash
python scripts/render_release.py --check
python scripts/render_release.py
```

The renderer writes only the README and integrated research report. It does not
rewrite retained evidence or checksum manifests. Repository checks reject stale
generated documents, invalid structured files and broken local file links.
