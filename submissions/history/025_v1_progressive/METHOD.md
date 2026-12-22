# Transformers — spatial coverage and prompt-guided pruning

We compress the frozen InternVL3.5 visual sequence at the projector. We use
all input images, tiles and thumbnails produced by the processor. The vision
encoder and pixel shuffle run unchanged. Selection is independent for each
image, so a complex image cannot consume another image's budget.

A 448-pixel tile produces a 16 by 16 grid of projected vectors. We divide
each grid into 4 by 4 cells and normalize each vector. The dot product with
a cell's mean normalized vector gives its average cosine similarity to the
cell. We favor vectors that differ from their surroundings and from the
image as a whole. A smaller norm term rewards strong activations. Clipped
standardized scores put those signals on comparable scales.

One or two content-ranked anchors per cell protect spatial coverage. All
remaining slots go to the highest scores across the image. This allows
fine details such as text, symbols and chart marks to compete for more
slots. We restore original sequence order before returning indices. For
nonstandard lengths we use sequence neighborhoods instead of assuming a
square grid.

The projector targets 40% of each image. For images with fewer than four tiles we increase this fraction linearly by up to six percentage points. Before language layer 4, we retain 65% of each remaining visual span, ranking by angular novelty, magnitude and similarity to the mean normalized prompt state. We protect local winners and all text. Earlier layers retain their own cache. We rely on shorter physical sequences for KV savings and perform no additional cache eviction.

All selection is deterministic. The method does not read answers, sample
identifiers, reference predictions or external files. It stores no discarded
vectors, attention maps, or cache entries. No parameters are learned, and
setup leaves the model and processor unchanged. No official score has been
measured.
