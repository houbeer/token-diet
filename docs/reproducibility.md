# Reproducibility

## What can be reproduced from this repository alone

| What | Command | Needs |
|---|---|---|
| The winning archive is intact | `cd submissions/winning && sha256sum -c SHA256SUMS` | nothing |
| The test suite | `pytest` | CPU torch, PyYAML, pytest |
| All figures | `python scripts/make_figures.py` | matplotlib, numpy |
| The score arithmetic (implied memory savings, iso-score curves) | `pytest tests/test_scoring.py` | as above |

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,figures]"
pytest
python scripts/make_figures.py
```

## What needs the competition files (not included)

| What | Command | Needs |
|---|---|---|
| Run a solution on dev samples | `evaluation/run_dev.py` (see [evaluation/README.md](../evaluation/README.md)) | model weights, dev split, organizers' `dev_tools` |
| Grade those predictions | the organizers' `evaluate_dev.py` | same |
| Rebuild `results/local_vs_official.csv` | `evaluation/analysis/local_vs_official.py` | the original project's archived prediction files |
| Rebuild the other `results/*.csv` | `scripts/build_results.py` | the original project's archived `summary.json` files |

The last two scripts document how the committed CSVs were derived. Their inputs are run files from
the original competition workspace, which contain competition content and are not published.

## Test inventory

| File | Tests | Type | What it shows |
|---|---:|---|---|
| `test_projector.py` | 26 | unit, synthetic tensors | valid sorted unique indices, cell and tile coverage, budget per image type, small-image floors, determinism, routing ramp, no LLM-layer pruning, in-LLM-cut configs rejected |
| `test_eviction.py` | 7 | unit, synthetic cache | turn-1 budget, `kv_cap` compliance, sinks / recent / text protection, per-image fairness, linear turn growth, missing metadata, `image_id = 0` for text |
| `test_state.py` | 4 | unit | one instance reused across samples behaves like a fresh one; budgets reset per conversation; no tensors kept in state; missing `turn_id` |
| `test_scoring.py` | 6 | unit + consistency | saving parts, accuracy caps, slowness penalty, FLOP-model scaling; all 13 recorded official rows are internally consistent (overall accuracy, implied memory saving); the documented combined-score discrepancy |
| `test_equivalence.py` | 2 | **synthetic equivalence** | the archive and the refactor return identical results for the A and B configs on about 41 scenarios × 2 repetitions (over 5,000 hook calls) |
| `test_packaging.py` | 7 | integrity | archive SHA-256, extracted files byte-identical to the zip, manifest/config consistency, METHOD length, allowed imports, code identity of the final-day packages |
| `test_configs.py` | 8 | integrity + smoke | configs match their archives; every shipped config runs through the hooks |
| **Total** | **60** | | all pass on CPU in about 40 s (Python 3.12.3 with torch 2.16.0+cpu, and in a fresh clone with torch 2.15.0+cpu) |

## Checks that were run but are not automated

| Check | Result | Why not in CI |
|---|---|---|
| **Real-model smoke test**: exact archive and clean package on 2 dev samples (`single_image-dev-00003`, 7 tiles; `single_image-dev-00015`, 1 tile), CPU fp32, transformers 4.55.4 | identical predictions, both equal to the full model; identical FLOPs, KV bytes and kept tokens (501 / 1,792 and 217 / 256). About 1 minute per 7-tile image. Outputs not included | needs model weights and competition data |
| **Mutation check**: five parameters of the refactor changed one at a time (contrast weight, text-rich ramp end, text share, coverage share, turn growth) | each change made `test_equivalence.py` fail | a one-off check that the equivalence test has teeth |
| **FLOP model against the organizers' reference cache**: 637 dev single-image samples | 0.0 maximum relative error | needs the reference cache |

## Tests that were not run

* **No GPU evaluation of the winning configuration** at any point: not before submission, and not
  for this repository.
* **No full-dev run of the clean package**; only the 2-sample smoke test above.
* **No run of the ablation configs** in `configs/experiments/`.
* **Python 3.10 and 3.11** were not run locally. Python 3.10 is in the CI matrix, but CI has not run because nothing
  has been pushed. Local checks used Python 3.12 only: the development venv (torch 2.16.0+cpu) and
  a fresh clone in a new venv (torch 2.15.0+cpu, `pip install -e ".[dev]"`), where all 60 tests pass (rerun after the final-day update: 60 passed in 39 s).
* Historical GPU numbers in `results/` were produced during the challenge (Kaggle, 2× T4, fp16)
  and were **not re-run** for this repository.
