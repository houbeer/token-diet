"""Per-conversation state: reuse of one instance across samples, resets, no stored content."""
from __future__ import annotations

import torch

from token_diet import WINNING_CONFIG, TokenDietSolution

from .helpers import attn_stats, budget, build_cache, cache_info, image_tokens, projector_info


def _run_sample(sol, tiles, norm, turns, seed):
    g = torch.Generator().manual_seed(seed)
    x = image_tokens(tiles, norm, g)
    kept = [sol.select("projector", x, projector_info(1, 0, x.shape[0]), budget()).idx.numel()]
    out = []
    for t in range(1, turns + 1):
        if t > 1:
            sol.on_new_turn(t, None, budget())
        tt, ids, tu = build_cache(kept, t)
        ci, st = cache_info(tt, ids, tu, t), attn_stats(len(tt), g)
        out.append([sol.evict(layer, ci, st, budget()).idx.tolist() for layer in range(28)])
    return kept, out


def _new():
    s = TokenDietSolution()
    s.setup(None, None, WINNING_CONFIG, "")
    return s


def test_reused_instance_equals_fresh_instance_after_a_dialogue():
    reused = _new()
    _run_sample(reused, 7, 10.0, 5, seed=1)         # long dialogue first
    a = _run_sample(reused, 3, 14.0, 1, seed=2)     # then a new single-image sample
    b = _run_sample(_new(), 3, 14.0, 1, seed=2)
    assert a == b


def test_turn1_budget_is_rebuilt_for_each_conversation():
    sol = _new()
    _run_sample(sol, 7, 10.0, 3, seed=3)
    budgets_first = dict(sol.state.layer_budget)
    _run_sample(sol, 1, 14.0, 1, seed=4)
    assert sol.state.layer_budget != budgets_first
    assert sol.state.turn == 1


def test_state_holds_no_tensors():
    """Rule: removed tokens / hidden states / cache entries are never kept for later restoration."""
    sol = _new()
    _run_sample(sol, 7, 11.0, 3, seed=5)
    for value in vars(sol.state).values():
        assert not isinstance(value, torch.Tensor)
        if isinstance(value, dict):
            assert all(isinstance(v, int) for v in value.values())


def test_missing_turn_id_falls_back_to_tracked_turn():
    sol = _new()
    kept, _ = _run_sample(sol, 5, 12.0, 2, seed=6)
    tt, ids, tu = build_cache(kept, 2)
    ci = cache_info(tt, ids, tu, 2, turn_none=True)
    ci.age = None
    r = sol.evict(14, ci, attn_stats(len(tt), torch.Generator().manual_seed(7)), budget())
    assert r is not None and r.idx.numel() < len(tt)
