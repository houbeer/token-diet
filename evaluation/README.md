# Evaluation

| Path | What it is | Runs without competition files? |
|---|---|---|
| `harness/engine.py` | Local emulation of the organizers' hook runner (round-8 version of the team's harness), copied unchanged | no |
| `run_dev.py` | Runs a solution folder or the clean package on dev samples and writes predictions in the official format | no |
| `analysis/local_vs_official.py` | Re-grades archived local predictions with the official markers and writes `results/local_vs_official.csv` | no |

**What is needed and not included:** the InternVL3.5-1B weights, the competition `dev` split, and
the organizers' `dev_tools` (`evaluate_dev.py`, `make_prompts.py`, `dev_full_cache/`). These are
competition material and are not redistributed here. Point `--data-root` at a workspace that has
them:

```
<workspace>/
  competition_data/dev/single_image.jsonl, multi_image.jsonl, multi_turn.jsonl (+ images)
  competition_data/train_set/train/single_image.jsonl ...   (required by the path discovery)
  competition_data/model/InternVL3_5-1B/ (or any folder containing model.safetensors)
  dev_tools/dev_tools/evaluate_dev.py, make_prompts.py, dev_full_cache/
```

**Harness provenance.** `engine.py` was written by the team during the challenge (Gemini track,
round 8). It replaces the unpublished `haick` runner with forward hooks on the HuggingFace model
(`transformers==4.55.4`). Its FLOP accounting matched the organizers' reference cache exactly on
all dev single-image samples. Accuracy transfer to the official runner was **not** reliable for
in-LLM cuts ([docs/methodology.md](../docs/methodology.md)).

**Checked command** (CPU, fp32, about 1 minute per 7-tile image, under 6.5 GB of RAM):

```bash
python evaluation/run_dev.py --data-root <workspace> --solution submissions/winning \
    --ids single_image-dev-00015 single_image-dev-00003 --device cpu --dtype float32 \
    --out runs/exact.jsonl
python evaluation/run_dev.py --data-root <workspace> --solution clean \
    --ids single_image-dev-00015 single_image-dev-00003 --device cpu --dtype float32 \
    --out runs/clean.jsonl
```

The outputs of the team's run are not included.
