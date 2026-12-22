# Projector-only visual selection with layer-wise cache eviction (Team Transformers)

**Selection.** Right after the projector, every visual token gets a score from its contrast to its 4x4 cell, its distinctiveness in the image and its norm. The best two tokens of every cell are always kept, so the whole image stays covered; the rest of the budget goes to the highest scores. The share kept depends on the image: photos keep 28%, text-rich images (low mean feature norm of the overview tile) up to 42%, with a continuous transition. One-tile images keep 85% and images of up to three tiles at least 40%, because they are cheap and lose detail quickly.

**No cut inside the language model.** The prompt is shortened once, before the first layer. Every layer then sees the same tokens at contiguous positions, and later questions can still use tokens that the first question did not need.

**Cache.** After each prompt, every layer's cache is cut to a share of the original prompt length (about 9% on average; less in early layers, more in late ones). Recent tokens and text are protected. Image entries are chosen by attention, with a fair share per image and spread-out coverage. Later turns get a growing allowance.

**Compliance.** Frozen model, no learned weights, deterministic, no sample identity used. Removed tokens and cache entries are never stored.
