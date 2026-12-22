# Figures

All figures are generated from `results/*.csv` by one script, with no model and no GPU:

```bash
pip install -e ".[figures]"
python scripts/make_figures.py
```

Colour encodes the hook contract throughout: **blue** = projector-only pruning, **orange** = one
cut inside the LLM, **aqua** = two cuts inside the LLM on routed images. Every mark is also
labelled directly. The palette was checked for colour-vision-deficiency separation.

| Figure | Shows | Data |
|---|---|---|
| `official_submissions` | Public score of every recorded submission | official |
| `local_vs_official_single` | Local vs official single-image retention on identical dev samples | local common80 + official |
| `rank_inversion` | Local dev score vs public score for four arms | local full dev + official |
| `accuracy_vs_compute` | Official accuracy against compute saved, with analytic iso-score curves | official + **analytic** curves |
| `task_retention_heatmap` | Retention per task stratum, four arms | local full dev (round 7) |
| `dialogue_turns` | Multi-turn mark by turn, with and without eviction | local val_locked (round 7) |
| `final_day` | The four final-day submissions and #119: public score, single, multi-turn, compute | official |
| `token_schedules` | Visual tokens visible to each LLM layer, per design | **analytic**, from the configs (not measured) |
| `learned_vs_heuristic` | Learned scorer vs heuristic across three splits | local (round 6) |

No point in any figure is simulated. The analytic curves and schedules are labelled as analytic
in the figure itself.
