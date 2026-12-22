# Progressive visual pruning with layer-wise cache eviction (Team Transformers)

**Selection.** Projected visual tokens are scored by local contrast and distinctiveness; the best tokens of every 4x4 cell are always kept.

**Schedule.** Text-rich images (low feature norm of the overview tile) enter layer 0 whole, are reduced before layer 1 with their original positions, and get a question-guided cut before layer 13. Other images are reduced after the projector and before layer 3. The question-guided cut uses the frozen model's own query and key projections. No token is removed before layer 0.

**Cache.** After each prompt, every layer's cache is cut to a share of the original prompt length (about 9.5% on average, less in early layers, more in late ones). Recent tokens and text are protected; the remaining budget goes to image entries by attention, shared fairly between images. Later turns get a small extra allowance.

**Compliance.** The base model stays frozen. Removed tokens and cache entries are never stored. Nothing depends on sample identity. Execution is deterministic.
