# Changelog

## 1.0.0 (2026-12-21)

First public version, prepared after the challenge ended.

* `submissions/winning/`: the exact archive submitted as #159 (SHA-256 `ca3a558e…`), extracted
  files and checksums.
* `submissions/history/`: the 12 other official submissions with recorded results (#25–#158).
* `src/token_diet/`: a documented refactor of the winning code path, tested for equivalence
  against the archive (synthetic inputs and a two-sample real-model CPU run).
* `results/`, `figures/`, `docs/`: official and local results with provenance, nine figures,
  methodology, research history, failure analysis and a verified literature review.
* CPU-only test suite (60 tests) and GitHub Actions workflow.
* `docs/publication_status.md`: publication permission and its scope.

The competition code itself was written during the challenge (December 2026). This repository
reorganises it and does not change the submitted method.
