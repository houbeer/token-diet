"""Text-richness detector used to adapt the visual token budget.

InternVL3.5 splits an image into up to 6 tiles plus a 448x448 thumbnail (the "overview tile"),
which the processor appends *after* the tiles. Each tile becomes 16x16 = 256 visual tokens after
pixel shuffle and the projector. Empirically (claude/experiments/ROUND5.md in the original
workspace), the mean L2 norm of the overview tile's projected tokens separates text-heavy images
(documents, charts, which have low norms) from natural photos: AUC 0.995 on 330 train images and 0.993 on dev,
0.961 for dev charts vs photos. No question, answer or sample identity is used.

The detector returns a continuous level in [0, 1] rather than a hard class, so the token budget
changes smoothly and a borderline image cannot flip between two very different behaviours.
"""
from __future__ import annotations

import torch

TOKENS_PER_TILE = 256


def overview_norm(tokens: torch.Tensor) -> float:
    """Mean L2 norm of the last 256 projected tokens (the thumbnail of a multi-tile image)."""
    return float(tokens[-TOKENS_PER_TILE:].float().norm(dim=-1).mean())


def text_richness_level(tokens: torch.Tensor, lo: float = 10.8, hi: float = 12.6) -> float:
    """Linear ramp: 1.0 at an overview norm <= ``lo`` (text-rich), 0.0 at >= ``hi`` (photo).

    Returns 0.0 when the ramp is degenerate or the image has fewer than one tile of tokens.
    """
    if hi <= lo or tokens.shape[0] < TOKENS_PER_TILE:
        return 0.0
    return max(0.0, min(1.0, (hi - overview_norm(tokens)) / (hi - lo)))
