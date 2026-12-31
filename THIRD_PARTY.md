# Third-party sources

The MIT license covers this project's original code. Dataset, model and framework
terms remain separate. Model weights, training text, original trajectories and
free-form model generations are not redistributed in the release.

| Source | Use and provenance |
|---|---|
| [ATBench](https://huggingface.co/datasets/AI45Research/ATBench) | Apache-2.0 dataset metadata; revision `de862a3d5363aa3928f70e2228b275135597226c`, source SHA-256 `80c534b5f3517c872b528a2e6b64e34495206968edd184f4aed563d39f0cca09` |
| [AgentDoG2-Qwen3.5-2B](https://huggingface.co/AI45Research/AgentDoG2-Qwen3.5-2B) | Native-prompt specialist and binary-score inference; configured checkpoint and runtime are retained in the original reports |
| [AgentDoG-Qwen3-4B](https://huggingface.co/AI45Research/AgentDoG-Qwen3-4B) | Binary specialist comparison; original provenance is retained |
| Qwen3.5-9B via Ollama | Direct and structured reviewer configurations; model digest and runtime are retained in the recovered general-review aggregate |
| [AgentDoG1.0 Training Data](https://huggingface.co/datasets/AI45Research/AgentDoG1.0-Training-Data) | Separate training release with related research lineage; its card uses `other` license metadata. Consult upstream terms before new training, redistribution or derivative use. No training text or fitted weights are included |
| [MiniLM-L6-H384-uncased](https://huggingface.co/nreimers/MiniLM-L6-H384-uncased) | Pretrained encoder used in the archived encoder fine-tuning experiment; checkpoint and source-file hashes are retained in that report |

ATBench and AgentDoG are upstream work, not datasets or foundation models created
by this project. The [artifact manifest](evidence/artifact-manifest.json) records
published workflow artifact digests. Source and model attribution do not establish
that benchmark examples were absent from model training or that labels are infallible.

Primary references are listed in the [research report](docs/research-report.md).
