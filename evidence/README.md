# Retained experimental evidence

Nine original GitHub Actions artifact archives were recovered on 2026-12-31 and
verified against GitHub-published archive SHA-256 digests. The original JSON files
are retained byte-for-byte under `historical/<artifact-id>/`. Archive identifiers,
run metadata and extracted file hashes are in [artifact-manifest.json](artifact-manifest.json).
The original ZIPs are not duplicated in this repository.

`source-index.json` contains the 120 development IDs, labels, diagnostic categories
and exact evidence hashes extracted from the pinned ATBench source. It contains
no trajectory text, generated free-form responses, training text or model weights.
The 880 reserved cases have only a count and manifest hash, not predictions.

`checksums.json` fixes evidence file membership and bytes. The release verifier
rejects missing, additional or changed evidence. These manifests provide traceable
file integrity, not an independent authentication of past model execution or labels.
Historical per-case predictions remain distinct from current reconstructed summaries.

Run `python -m redteam_lab.release verify` after the documented installation.
