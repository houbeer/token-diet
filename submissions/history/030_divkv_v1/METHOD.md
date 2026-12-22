# Transformers: DivKV (diversity-selected visual tokens + attention-guided KV eviction)

1. **What it does.** Two physical compression steps, both content-dependent.
   *Visual tokens:* for every image, after the projector, we keep a quarter of the visual tokens,
   chosen by greedy max-min diversity (farthest-point sampling on the cosine distance between the
   projected tokens). The first token is the most atypical one; each next token is the one farthest
   from everything already kept. Redundant background collapses to a few representatives, while
   distinct regions (text, objects, edges) keep a token each, in every tile including the thumbnail.
   Dropped tokens never enter the language model.
   *KV cache:* after each turn's prefill, and during decoding if the harness cap is exceeded, every
   layer keeps (a) the first 4 positions (attention sinks), (b) the 24 most recent positions (the
   question and generation prompt), and (c) the heaviest hitters by a blend of the latest query's
   attention and cumulative attention divided by each position's exposure (number of later
   positions), which removes the bias of cumulative scores towards old tokens. Evicted entries are
   discarded.

2. **Stages and budget.** `projector` (keep 25% of each image's tokens, at least 16) and
   `kv_cache` (keep 35% of each layer's cache after turn-1 prefill, at least 64 entries). From turn
   2 on, each layer's budget is frozen at its turn-1 size plus 64 entries, so repeated turns do not
   compound eviction while memory stays bounded. `on_new_turn` tracks the conversation turn. The
   first answer token is produced by the prefill (before eviction), so eviction mainly affects
   later answer tokens.

3. **Training.** None (heuristic). Deterministic, no randomness, no side storage.

4. **Results.** No official-harness measurement yet. Synthetic hook tests pass; a local CPU
   check runs the real model with the projector stage only. FLOPs, memory and accuracy have not yet
   been measured with the full method.
