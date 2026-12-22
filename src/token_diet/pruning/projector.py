"""Content-based visual token selection after the projector ("cell-coverage" selection).

Each 448x448 tile yields a 16x16 grid of projected visual tokens. The grid is split into 16
cells of 4x4 tokens. Every token is scored by three question-agnostic signals:

* **local contrast**: cosine distance to its cell's mean direction (edges, glyphs, object
  boundaries stand out from flat surroundings);
* **global distinctiveness**: cosine distance to the whole image's mean direction;
* **magnitude**: the token's L2 norm (small weight).

Each signal is z-scored and clipped before mixing (0.60 / 0.40 / 0.15 by default). The best
``cell_reserve`` tokens of *every* cell are kept unconditionally, which guarantees spatial coverage
of the whole image, thumbnail included; the remaining budget goes to the highest scores anywhere in
the image, so detailed regions (text lines, chart marks) can claim more than their share.

The scoring is the Grid40 selector written by the Codex track (official submission #26),
adopted unchanged by every later Transformers submission, including the winning #159.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..utils.tensor_ops import block_winners, top_k_sorted, zscore

TOKENS_PER_TILE = 256


@dataclass(frozen=True)
class ProjectorBudget:
    """How many of an image's projected tokens survive.

    ``small_bonus`` adds up to +8 points for images below 1024 tokens. ``small_tile_1`` and
    ``small_tile_3`` are floors for 1-tile (<= 256 tokens) and up-to-3-tile (<= 768 tokens)
    images: they cost little compute and lose detail quickly (counting, small diagrams).
    """

    small_bonus: float = 0.08
    small_tile_1: float = 0.0
    small_tile_3: float = 0.0

    def fraction(self, n: int, base: float, allow_small_tile: bool = True) -> float:
        frac = base + self.small_bonus * max(0.0, 1.0 - n / 1024.0)
        if allow_small_tile:
            if self.small_tile_1 > 0.0 and n <= 256:
                frac = max(frac, self.small_tile_1)
            elif self.small_tile_3 > 0.0 and n <= 768:
                frac = max(frac, self.small_tile_3)
        return min(1.0, frac)


@dataclass(frozen=True)
class CellCoverageSelector:
    """Score and select projected visual tokens of one image (see module docstring)."""

    contrast_w: float = 0.60
    distinct_w: float = 0.40
    norm_w: float = 0.15
    cell_reserve: int = 2

    def scores(self, tokens: torch.Tensor):
        """Per-cell scores ``[cells, 16]`` and the cell index grid ``[cells, 16]``.

        Requires ``n`` to be a multiple of 256 (whole tiles).
        """
        n = tokens.shape[0]
        x = tokens.float()
        size = x.norm(dim=-1)
        u = F.normalize(x, dim=-1)
        # [tiles, row-block, row-in-block, col-block, col-in-block] -> one row of 16 per 4x4 cell
        grid = torch.arange(n, device=tokens.device).view(-1, 4, 4, 4, 4).transpose(2, 3).reshape(-1, 16)
        cu = u[grid]
        contrast = 1.0 - (cu * F.normalize(cu.mean(1, keepdim=True), dim=-1)).sum(-1)
        distinct = 1.0 - (cu * F.normalize(u.mean(0), dim=0)).sum(-1)
        score = self.contrast_w * zscore(contrast) + self.distinct_w * zscore(distinct) + self.norm_w * zscore(size[grid])
        return score, grid

    def select(self, tokens: torch.Tensor, k: int) -> torch.Tensor:
        """Sorted indices of the ``k`` (or more, for coverage) kept tokens."""
        n = tokens.shape[0]
        if n % TOKENS_PER_TILE:
            return self._select_sequence(tokens, k)
        score, grid = self.scores(tokens)
        reserve = self.cell_reserve if k >= self.cell_reserve * grid.shape[0] else 1
        if reserve > 0:
            top = torch.topk(score, reserve, dim=1).indices
            score = score.scatter(1, top, float("inf"))
        chosen = top_k_sorted(score.flatten(), max(k, grid.shape[0] * reserve))
        return torch.sort(grid.flatten()[chosen]).values

    def _select_sequence(self, tokens: torch.Tensor, k: int) -> torch.Tensor:
        """Fallback for lengths that are not whole tiles: 1-D blocks of 16 instead of 4x4 cells."""
        n = tokens.shape[0]
        x = tokens.float()
        u = F.normalize(x, dim=-1)
        s = zscore(1.0 - u @ F.normalize(u.mean(0), dim=0)) + self.norm_w * zscore(x.norm(dim=-1))
        s = s.clone()
        s[block_winners(s, 16)] = float("inf")
        return top_k_sorted(s, max(k, (n + 15) // 16))


def keep_count(n: int, frac: float) -> int:
    """Number of tokens a fraction keeps (at least one)."""
    return max(1, int(n * frac))
