# Wide-Projector Safe-Contract Visual Compression & Anti-Forgetting DivKV (Team Transformers — R8_2_SmallTileSafe)

**Motivation.** Anchored on our validated submission #119 (MTKV, 74.77), forensic analysis showed that blind 60% projector pruning discards critical fine text, digits, and small countable objects before the LLM reads the question, while text accumulation in advanced dialogue turns crowds out visual KV entries.

**Projector Stage.** Clean 4x4 cell-reserved (`cell_reserve=2`) spatial contrast/distinctiveness pruning retains `projector_keep=0.4` on the primary image (with single-image-safe small-tile protection and compact `multi_p_keep_override=0.4` on additional images).

**LLM Stage.** Strictly at most one question-conditioned visual cut per prefill at `llm_layer=3` (`llm_keep=0.45`, keeping ~17-18% deep visual tokens across layers K..27; multi-image prompts use `llm_layer=3`, `llm_keep=0.45`), preserving the exact single-cut positional contract with optional value-weighted attention and 1D neighbor continuity.

**KV Cache Stage.** Layer-profiled eviction targets ~90% Turn-1 memory savings with linear turn growth, true-age attention normalization, balanced `text_share=0.6`, `w_cum=0.5`, `cover_frac=0.4`, and per-image fair spatial coverage.

**Compliance.** Frozen InternVL3.5-1B; zero retained discarded tokens; deterministic heuristic; no sample-ID logic.
