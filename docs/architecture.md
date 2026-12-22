# Architecture

This page describes where the method plugs into the model and how a request flows through it.
For the reasoning behind each choice, see [winning_solution.md](winning_solution.md).

## The model and the token budget

The base model is **InternVL3.5-1B**: an InternViT vision encoder, an MLP projector, and a
28-layer Qwen3 language model (8 KV heads × 128 dimensions). The model weights were frozen.

| Quantity | Value | Consequence |
|---|---|---|
| Image tile | 448 × 448 px → 16 × 16 = **256 visual tokens** after pixel shuffle | Token count is set by the number of tiles, not by content |
| Tiles per image | up to 6 dynamic tiles + 1 thumbnail (the thumbnail is the **last** 256 tokens) | A large image costs up to 1,792 visual tokens |
| LLM layers | 28 | Every token kept at the projector is paid for in all 28 layers |
| KV cache | 2 × 8 heads × 128 dims × 2 bytes = **4,096 B per token per layer** | Memory is proportional to the number of cached tokens per layer |

Visual tokens make up most of a typical prompt: a 7-tile image is 1,792 tokens, against a
question of a few dozen tokens. Reducing them is therefore the main lever on both compute and
memory.

## The challenge hook contract

The organizers' runner, which was never published, loads a `Solution` class and calls it at fixed points.
These signatures come from the official template. The `haick` module that provides `Keep` and
`Merge` was not distributed; [`src/token_diet/hooks.py`](../src/token_diet/hooks.py) registers a
local stand-in so that the archived code can be imported and tested.

| Hook | When it is called | What it may return |
|---|---|---|
| `setup(model, processor, config, weights_dir)` | once | – |
| `select("encoder", tokens, info, budget)` | patch features of one image | `Keep(idx)`, `Merge(...)` or `None` |
| `select("projector", tokens, info, budget)` | visual tokens of one image, before the LLM | same |
| `select("llm_layer_k", tokens, info, budget)` | hidden states before LLM layer *k*, prefill only | same; affects layers ≥ *k* |
| `evict(layer, cache_info, attn_stats, budget)` | after each prefill, and during decoding when a layer exceeds `budget.kv_cap(layer)` | `Keep(idx)` of cache positions, or `None` |
| `on_new_turn(turn_id, info, budget)` | before turns 2, 3, … of a dialogue | nothing |

`info` carries `token_type` (`image` / `prompt` / `history` / `generated`), `image_id`,
`patch_pos`, `grid_size` and `turn_id`. `cache_info` carries `length`, `token_type`, `image_id`,
`turn_id` and `age`, and `attn_stats` carries `cumulative` and `last` attention received per
cached position.

## What the winning submission uses

The winning submission (**#159, Final A**) declares only two stages, `projector` and
`kv_cache`. It **never cuts inside the language model**: every `llm_layer_k` call returns
`None`.

```mermaid
flowchart LR
    IMG["Image<br/>1-7 tiles"] --> ENC["Vision encoder<br/>(frozen)"]
    ENC --> PROJ["MLP projector<br/>256 tokens / tile"]
    PROJ --> SEL{{"select('projector')<br/>Grid cell coverage<br/>+ adaptive keep ratio"}}
    TXT["Question text"] --> LLM
    SEL -- "28-42% of visual tokens<br/>(more for tiny images)" --> LLM["Qwen3 LLM, 28 layers<br/>(frozen; no in-LLM cut)"]
    LLM --> KV[("KV cache<br/>per layer")]
    KV --> EV{{"evict(layer)<br/>layer-profiled budget<br/>sinks + recent + text<br/>+ fair image quotas"}}
    EV --> KV
    LLM --> ANS["Answer"]
    ANS -. "own answer becomes<br/>history for turn t+1" .-> TXT
```

### Request flow

1. **Projector selection** ([`pruning/projector.py`](../src/token_diet/pruning/projector.py)).
   Each image's tokens are split into 4 × 4 cells of 16 tokens. Every token gets a score:
   0.6 · z(contrast to its cell mean) + 0.4 · z(distinctiveness from the image mean) +
   0.15 · z(norm). The two best tokens of every cell are always kept. The rest of the
   budget goes to the highest scores, and the kept indices are returned in their original order.
2. **Budget routing** ([`routing/richness.py`](../src/token_diet/routing/richness.py)). The
   keep ratio for the first image of turn 1 depends on the mean feature norm of the thumbnail tile:
   a low norm indicates a text-rich image. The ratio ramps linearly from 0.28 (photo, norm ≥
   12.6) to 0.42 (text-rich, norm ≤ 10.8). Later images use 0.35. Images of 1 tile keep at least 85%,
   images of ≤ 3 tiles keep at least 40%, and smaller images get a bonus of 0.08 · (1 − n / 1024).
3. **Prefill.** All 28 layers see the same shortened sequence at contiguous positions. Because
   nothing is removed inside the LLM, the method does not depend on how the runner renumbers
   positions after an in-LLM cut. That dependence is what hurt two earlier submissions
   ([failure_analysis.md](failure_analysis.md)).
4. **KV-cache eviction** ([`cache/eviction.py`](../src/token_diet/cache/eviction.py)). After
   prefill, each layer keeps about `0.09 × profile[layer] × (text tokens + original image tokens)`
   entries. The profile is 0.25 for layers 0–7, 0.8 for 8–12, 1.9 for 13–17 and 1.35 for 18–27,
   normalised to mean 1, with at least 48 entries. Four sink tokens, the last 16 tokens and up to 60% text are
   protected. Image entries are ranked by `last + 0.5 · cumulative / (exposure + age)`, with a fair
   quota per (image, turn) and 40% of each quota reserved for spread-out block coverage.
5. **Later turns** ([`solution.py`](../src/token_diet/solution.py)). The per-layer budget grows by
   `min(144, 36 · (t − 1)) · share` plus the memory share of any new image tokens, so later turns
   are not starved by accumulated conversation text.

## Repository layout

| Path | Role |
|---|---|
| `submissions/winning/` | The **exact** archive that was submitted as #159, its extracted files and SHA-256 sums. This is the source of truth. |
| `submissions/history/` | Extracted files of the 12 other official submissions with recorded results (#25–#158) |
| `src/token_diet/` | A readable refactor of the winning code path, with module boundaries and docstrings |
| `tests/` | Unit, synthetic-equivalence and packaging tests (CPU only) |
| `evaluation/` | Local hook-emulating harness and analysis scripts. These need the competition files, which are not included. |
| `results/` | Every number used in the README and figures, as CSV, with its source |
| `figures/` | Generated by `scripts/make_figures.py` from `results/` |
| `configs/` | The winning configuration and documented, **unevaluated** ablation configs |
| `experiments/registry.csv` | One row per candidate across all rounds, with lineage and evidence |

The refactor and the archive are kept apart on purpose. `tests/test_equivalence.py` drives both with
the same synthetic inputs (over 5,000 hook calls) and requires identical outputs. A two-sample
real-model CPU run also gave identical predictions, FLOPs, KV memory and kept-token counts
([reproducibility.md](reproducibility.md)). This is strong evidence of equivalence on the code paths those inputs exercise. It
does not prove equivalence on every possible input, so the archive stays the reference.
