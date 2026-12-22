"""Visual token selection: index validity, coverage, budgets, determinism, routing."""
from __future__ import annotations

import pytest
import torch

from token_diet import WINNING_CONFIG, TokenDietSolution
from token_diet.pruning.projector import CellCoverageSelector, ProjectorBudget
from token_diet.routing.richness import text_richness_level

from .helpers import budget, image_tokens, projector_info


def _fresh():
    s = TokenDietSolution()
    s.setup(None, None, WINNING_CONFIG, "")
    return s


def _select(sol, x, turn=1, image_id=0):
    return sol.select("projector", x, projector_info(turn, image_id, x.shape[0]), budget())


@pytest.mark.parametrize("tiles", [1, 2, 3, 5, 7])
@pytest.mark.parametrize("norm", [10.0, 12.0, 14.0])
def test_indices_are_valid_sorted_unique(tiles, norm):
    x = image_tokens(tiles, norm, torch.Generator().manual_seed(tiles))
    r = _select(_fresh(), x)
    idx = r.idx
    assert idx.dtype == torch.long and idx.dim() == 1
    assert idx.unique().numel() == idx.numel()
    assert bool((idx[1:] > idx[:-1]).all()) and int(idx.min()) >= 0 and int(idx.max()) < x.shape[0]


@pytest.mark.parametrize("tiles", [3, 7])
def test_every_cell_and_every_tile_is_covered(tiles):
    x = image_tokens(tiles, 14.0, torch.Generator().manual_seed(0))
    idx = _select(_fresh(), x).idx
    grid = torch.arange(x.shape[0]).view(-1, 4, 4, 4, 4).transpose(2, 3).reshape(-1, 16)
    kept = torch.zeros(x.shape[0], dtype=torch.bool)
    kept[idx] = True
    per_cell = kept[grid].sum(1)
    assert int(per_cell.min()) >= 2  # cell_reserve = 2 tokens per 4x4 cell
    assert len((idx // 256).unique()) == tiles  # thumbnail and every tile keep tokens


def test_budget_follows_text_richness():
    """Photos (high overview norm) keep 28%, text-rich images up to 42%, linearly in between."""
    g = torch.Generator().manual_seed(1)
    counts = {}
    for norm in (14.0, 12.6, 11.7, 10.8, 9.0):
        x = image_tokens(7, norm, g)
        counts[norm] = _select(_fresh(), x).idx.numel()
    n = 7 * 256
    bonus = 0.08 * max(0.0, 1 - n / 1024)  # 0 for 7 tiles
    assert counts[14.0] == counts[12.6] == int(n * (0.28 + bonus))
    assert counts[10.8] == counts[9.0] == int(n * (0.42 + bonus))
    assert counts[12.6] < counts[11.7] < counts[10.8]


def test_richness_level_ramp():
    g = torch.Generator().manual_seed(2)
    assert text_richness_level(image_tokens(3, 14.0, g)) == 0.0
    assert text_richness_level(image_tokens(3, 9.0, g)) == 1.0
    assert 0.4 < text_richness_level(image_tokens(3, 11.7, g)) < 0.6
    assert text_richness_level(torch.ones(100, 8)) == 0.0  # less than one tile: no routing


def test_small_images_keep_more():
    sol = _fresh()
    g = torch.Generator().manual_seed(3)
    one = _select(sol, image_tokens(1, 14.0, g))
    assert one.idx.numel() == int(256 * 0.85)
    sol = _fresh()
    three = _select(sol, image_tokens(3, 14.0, g))
    assert three.idx.numel() == int(768 * max(0.40, 0.28 + 0.08 * 0.25))


def test_later_images_use_multi_image_share_and_no_small_tile_floor():
    sol = _fresh()
    g = torch.Generator().manual_seed(4)
    _select(sol, image_tokens(7, 9.0, g), image_id=0)               # first image (text-rich)
    second = _select(sol, image_tokens(1, 9.0, g), image_id=1)     # second image, 1 tile
    assert second.idx.numel() == int(256 * (0.35 + 0.08 * 0.75))   # no 85% floor for later images


def test_selection_is_deterministic():
    x = image_tokens(5, 11.0, torch.Generator().manual_seed(5))
    a, b = _select(_fresh(), x).idx, _select(_fresh(), x.clone()).idx
    assert torch.equal(a, b)


def test_non_tile_lengths_fall_back_to_sequence_blocks():
    sel = CellCoverageSelector()
    x = torch.randn(300, 64)
    idx = sel.select(x, 90)
    assert idx.numel() >= 90 and idx.unique().numel() == idx.numel()
    assert len(set((idx // 16).tolist())) == (300 + 15) // 16  # one per block of 16


def test_budget_fraction_caps_at_one():
    b = ProjectorBudget(small_bonus=0.08, small_tile_1=0.99)
    assert b.fraction(100, 0.95) == 1.0


def test_llm_layers_never_prune():
    sol = _fresh()
    h = torch.zeros(50, 8)
    info = projector_info(1, 0, 50)
    assert all(sol.select(f"llm_layer_{k}", h, info, budget()) is None for k in range(28))
    assert sol.select("encoder", h, info, budget()) is None


def test_llm_cut_configs_are_rejected():
    with pytest.raises(NotImplementedError):
        TokenDietSolution().setup(None, None, dict(WINNING_CONFIG, llm_keep=0.45), "")
