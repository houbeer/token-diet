# Results

Every number in the README, the docs and the figures comes from a file in this folder. Numbers
from different splits are **not** comparable; see the split definitions in
[docs/methodology.md](../docs/methodology.md#how-comparable-are-the-numbers-in-this-repository).

| File | Content | Origin |
|---|---|---|
| `official_leaderboard.csv` | Official public score and per-setting values of every recorded submission. Private, custom and total values and cost used are available for #159 only. | Leaderboard bot results relayed by the team, and the final leaderboard. The `evidence` column names the source of each row. |
| `local_vs_official.csv` | Local single-image retention on the 80 dev samples shared by all early runs (and on all 637 when available), next to the official value | `evaluation/analysis/local_vs_official.py`, re-grading archived predictions with the official markers |
| `local_gpu_runs.csv` | One row per (round, split, arm, runner convention) of the round-6 and round-7 GPU evaluations | `scripts/build_results.py` from the archived `summary.json` files (Kaggle, 2× T4, fp16) |
| `task_breakdown.csv` | Marks, full-model marks, retention and compute saved per task stratum | same |
| `dialogue_turns.csv` | Mean multi-turn mark `exp(-KL/0.3)` by turn index, own-answer history | same |

## Provenance of the official values

| Rows | Source |
|---|---|
| #25–#119 | leaderboard bot results relayed by the team during the challenge, recorded in the team's notes |
| #155, #156, #158, #159 (per setting) | Discord bot messages; every value was checked against the screenshots on 2026-12-21 (all match). The screenshots are kept privately because they show other participants |
| The #155–#159 ID-to-method mapping | author-provided. The bot messages show IDs only, so the mapping is **not** evidenced by the screenshots |
| #159 final rank and score 70.2178 | the organizers' final leaderboard page (screenshot checked): rank 1, raw score 70.2178, runner-up 67.8642 |
| #159 full-precision public, private, custom, combined values and cost used | author-provided text. They are not visible in the screenshots, which show 70.2178 and 75.62 |

## Things that are deliberately missing

* **Private and combined scores of every submission except #159**: not recorded. This includes
  #155, which had the team's highest public score.
* **Any GPU evaluation of Final A or Final B** before submission. The configuration-only ablations
  in `configs/experiments/` have not been run either.
* **Local result files for the R8_2 and R8_8 full-dev runs**: their summary numbers were reported
  in the final-day session, but the files are not in the project.
* **Model predictions on competition data** beyond the two smoke-test samples: the predictions
  contain competition content and are not redistributed.

## Known inconsistency

The combined score of #159 (70.21777966577383) is 0.09870087363544 above 0.3 × public + 0.7 ×
private (70.11907879213840). This is reported, not corrected. See
[docs/winning_solution.md](../docs/winning_solution.md).
