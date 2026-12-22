# Transformers: DivKV v3 (cell-coverage projection, text-guided layer pruning, budgeted KV eviction)

1. **What it does.** Three content-dependent physical reductions.
   *Projector:* each 448px tile yields 16x16 visual tokens. We split them into 4x4 cells and score
   every token by local contrast (distance from its cell mean), global distinctiveness (distance
   from the image mean) and norm. Each cell keeps its best token(s), so no region of any tile
   (including the thumbnail) disappears; remaining slots go to the highest scores. Small images keep
   a slightly larger share.
   *LLM layer 3:* before layer 3 we compute, with that layer's own frozen query/key projections
   (read-only, counted as hook cost), the attention that the last 8 prompt tokens (the end of the
   question and the answer-format instruction) would pay to each image token. Each image keeps its most attended tokens, with one guaranteed per block of 16
   consecutive image tokens. Text is never pruned here.
   *KV cache:* after each turn's prefill, every layer is cut to a budget proportional to the
   original (pre-pruning) prompt length. Attention sinks and the recent window are kept; question,
   dialogue history and answers are protected next (up to 60% of the budget); image entries are
   ranked by the latest query's attention plus exposure-normalised cumulative attention, with 30%
   of the image budget reserved for evenly spread coverage so later turns keep visual context.

2. **Stages and budget.** projector (40% of each image's tokens, up to 48% for small images),
   llm (layer 3, 45% of the remaining image tokens), kv_cache (9.5% of the original prompt length
   per layer on average, at least 48 entries). From turn 2 on, each layer's budget is frozen at its turn-1
   value plus 64 entries (plus 9.5% of any new image tokens), so eviction never compounds.
   on_new_turn tracks turns.

   The KV budget is split unevenly over layers: layers 0-7 get 0.25 shares, 8-12 0.8, 13-17 1.9 and
   18-27 1.35, because decoding is insensitive to eviction in early layers.

3. **Training.** None (heuristic, deterministic). The layer shares were picked on 8 dialogues of the
   official training set. The cell-coverage scoring builds on our
   teammate's Grid selector.

4. **Results.** Local hook-emulating harness only (not official); see the team report.
