# Contributing

Install `python -m pip install -e '.[analysis,test]'`. Before a change, run the
tests, `python -m redteam_lab.release verify`, and `python scripts/check_repository.py`.
The optional neural dependencies exercise the small local encoder implementation tests.

Keep original recovered JSON evidence byte-for-byte intact. New measurements need
a separate versioned output, data/model/runtime fingerprints, attempted-call and
failure accounting, and a declared analysis before examining the evaluation outcomes.
Do not replace failed outputs, optimize on the reserved cases or relabel observations
to improve a headline number. Code changes do not retroactively create model evidence.

Report class-conditional denominators, utility, coverage and failure treatment with
safety metrics. Distinguish exploratory fitting, in-sample analysis, independent
evaluation and hypothetical loss assumptions. Preserve unknown or undefined rates
as such. Changes to source or statistical assumptions need an explicit interpretation.

Current reproduction uses retained predictions and derived-analysis refits. Fresh
inference and neural training require their own environments and upstream terms;
their outcomes are not reproduced by a passing test suite. Historical inference
workflows are documentation under `docs/history/workflows/`, not active jobs.
