# Experiment registry

`registry.csv` has one row per candidate or candidate group (39 rows) across all rounds:

| Column | Meaning |
|---|---|
| `candidate`, `round`, `track` | name, round (1–8 or final), and which assistant-supported track built it |
| `family` | A projector pruning · B progressive / in-LLM pruning · C adaptive routing · D learned scoring · E multi-image fairness · F KV eviction · G safe contract |
| `parent`, `source_location` | lineage, and where the code lived in the original project |
| `projector_selection`, `projector_keep`, `llm_cuts`, `kv_cache`, `routing`, `training` | what the candidate does |
| `local_screen`, `holdout_or_val`, `local_full_dev_score` | local evidence, with its split named in the cell |
| `official_submission`, `public_score` | official result, if any |
| `known_weaknesses`, `runner_risk`, `evidence` | what went wrong or could go wrong, and the source |

Empty cells mean "not measured" or "not recorded", never zero. The narrative version is
[docs/experiment_history.md](../docs/experiment_history.md).
