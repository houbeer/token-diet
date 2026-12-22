# Safe-Contract Progressive Visual Compression & Anti-Forgetting DivKV (Team Transformers — R7_1_MTKV)

**Motivation.** Early layer-3 visual pruning degrades dense single-image tasks (documents, charts, counting) while flat multi-turn KV budgets cause advanced-turn forgetting. This heuristic method preserves the single-LLM-cut hook contract (zero layer-0/layer-1 or multi-cut positional drift) while improving visual retention and multi-turn cache memory.

**Projector Stage.** Visual tokens are scored via 4x4 cell contrast and distinctiveness. Small-tile images (<=3 tiles) receive a higher retention floor at negligible mean FLOP cost. A uniform projector keep ratio is applied.

**LLM Stage.** At most one question-guided visual pruning cut occurs at layer 3 (or layer 13/8 under continuous projector adaptation), using frozen query/key projections with guaranteed spatial block coverage.

**KV Cache Stage.** Layer-profiled eviction targets ~90% memory savings on Turn 1, with linear per-turn growth for advanced turns, true-age attention normalization, text protection, and per-image fair quotas with intra-image spatial coverage.

**Compliance.** Base model strictly frozen; discarded tokens are never retained; deterministic heuristic; no sample-ID logic.
