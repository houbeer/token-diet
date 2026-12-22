# Ablation configs (not evaluated)

Single-factor variations of the winning configuration, runnable with `token_diet.solution`
(or the archived `submissions/winning/solution.py`). **No results for these exist in this
repository.** They isolate two design choices of #159 for anyone re-running the harness:

| file | change vs `configs/winning.yaml` | question it answers |
|---|---|---|
| `no_small_tile.yaml` | `small_tile_1: 0`, `small_tile_3: 0` | value of the 1-3 tile floors (CountBench, small diagrams) |
| `uniform_040.yaml` | uniform 40% projector (Grid40 budget) + MTKV eviction | adaptive 28-42% vs a fixed 40% |

Historical configurations that cut inside the LLM (r3a, MTKV, Folio Line, G7, R8_8, ...) run only
with their own code under `submissions/history/`.

Turning KV eviction off cannot be done with a configuration alone: from turn 2 on, the code caps each
layer at its turn-1 size plus a growth allowance. To measure the cost of eviction, have the harness
skip `evict` instead. That is what the round-7 `noevict` runs did (`results/local_gpu_runs.csv`).
