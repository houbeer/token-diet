# DivKV r4 (team Transformers)

Training-free heuristic. The model, processor and settings are never modified; all decisions are physical
removals made inside the documented hooks. No external weights.

**Projector.** Tokens are scored by local contrast, global distinctiveness and norm. Every 4x4 cell of every
tile keeps its strongest token, so no region or tile is dropped, and the remaining places (40% in total,
slightly more for small images) go to the best scores anywhere in the image.

**LLM layer 3.** The attention that the last question tokens would give to each image token is computed with
this layer's frozen query and key projections (read-only, counted as hook cost). Each image keeps its most
attended tokens (45%), with one guaranteed token per block of 16. Attention cost is quadratic, so a fixed share compresses
long multi-image prompts more than short ones. With several images the share therefore rises, up to 80%,
until the prompt reaches 14% of its unpruned language-model cost. With a single image, up to 16 earlier
question tokens also vote, each weighted by how much it looks at the image.

**KV cache.** After each turn's prefill every layer is cut to a budget proportional to the original prompt
length (9.5% on average, then frozen with a small growth per turn). Layers 13 to 27 get more than layers 0 to
7, following an ablation in which early layers tolerated eviction best on the first turn. Attention sinks, the
latest 16 entries and text are protected first. Image entries are ranked by the latest query's attention plus
cumulative attention corrected for exposure time.
When several images are live, the image budget is divided between them in proportion to their live size, and
each image keeps its own best entries. Without this, a first question about one image evicts the others, and
later questions about them fail. Ids and turn numbers of live entries come from the cache metadata.

**State.** Only counters, per-layer budgets and the turn number are kept between hooks, and they are reset for
every conversation. No discarded token, feature or cache entry is stored. The method is deterministic.
