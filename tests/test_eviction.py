"""KV-cache eviction: budget compliance, protected entries, fairness, metadata robustness."""
from __future__ import annotations

import torch

from token_diet import WINNING_CONFIG, TokenDietSolution
from token_diet.cache.eviction import DEFAULT_LAYER_PROFILE, normalised_profile

from .helpers import attn_stats, budget, build_cache, cache_info, image_tokens, projector_info

PROFILE = normalised_profile(DEFAULT_LAYER_PROFILE)


def _prefilled(tiles=(7,), norms=(14.0,)):
    """A solution that has seen the projector calls of one sample; returns (sol, kept, n_orig)."""
    sol = TokenDietSolution()
    sol.setup(None, None, WINNING_CONFIG, "")
    g = torch.Generator().manual_seed(0)
    kept = []
    for i, (t, nm) in enumerate(zip(tiles, norms)):
        x = image_tokens(t, nm, g)
        kept.append(sol.select("projector", x, projector_info(1, i, x.shape[0]), budget()).idx.numel())
    return sol, kept, 256 * sum(tiles)


def _evict_all(sol, ci, stats, bud=None):
    return {layer: sol.evict(layer, ci, stats, bud or budget()) for layer in range(28)}


def test_turn1_budget_is_share_of_original_prompt_length():
    sol, kept, n_orig = _prefilled()
    tt, ids, tu = build_cache(kept, 1)
    n_text = sum(t != "image" for t in tt)
    res = _evict_all(sol, cache_info(tt, ids, tu, 1), attn_stats(len(tt), torch.Generator().manual_seed(1)))
    for layer, r in res.items():
        expected = max(48, int(round(0.09 * PROFILE[layer] * (n_text + n_orig))))
        assert r.idx.numel() == min(expected, len(tt))
        assert r.idx.unique().numel() == r.idx.numel()
    mean_kept = sum(r.idx.numel() for r in res.values()) / 28
    assert mean_kept < 0.11 * (n_text + n_orig)  # roughly 9% of the unpruned prompt on average


def test_sinks_recent_and_text_are_protected():
    sol, kept, _ = _prefilled()
    tt, ids, tu = build_cache(kept, 1)
    n = len(tt)
    r = sol.evict(20, cache_info(tt, ids, tu, 1), attn_stats(n, torch.Generator().manual_seed(2)), budget())
    keep = set(r.idx.tolist())
    assert set(range(4)) <= keep and set(range(n - 16, n)) <= keep
    n_text_kept = sum(1 for i in keep if tt[i] != "image")
    n_text = sum(1 for t in tt if t != "image")
    assert n_text_kept >= min(n_text, int(0.6 * len(keep)) - 20)


def test_each_image_keeps_a_fair_share():
    sol, kept, _ = _prefilled(tiles=(7, 7, 7), norms=(14.0, 14.0, 14.0))
    tt, ids, tu = build_cache(kept, 1)
    stats = attn_stats(len(tt), torch.Generator().manual_seed(3))
    stats.last[[i for i, v in enumerate(ids) if v == 0]] *= 50  # image 0 hogs attention
    r = sol.evict(15, cache_info(tt, ids, tu, 1), stats, budget())
    per_image = [sum(1 for i in r.idx.tolist() if ids[i] == k) for k in range(3)]
    assert min(per_image) > 0.5 * max(per_image)


def test_kv_cap_is_respected():
    sol, kept, _ = _prefilled()
    tt, ids, tu = build_cache(kept, 1)
    res = _evict_all(sol, cache_info(tt, ids, tu, 1), attn_stats(len(tt), torch.Generator().manual_seed(4)), budget(40))
    assert all(r.idx.numel() <= 40 for r in res.values())


def test_budget_grows_linearly_with_turns_up_to_cap():
    sol, kept, _ = _prefilled()
    g = torch.Generator().manual_seed(5)
    sizes = []
    for t in range(1, 7):
        if t > 1:
            sol.on_new_turn(t, None, budget())
        tt, ids, tu = build_cache(kept, t)
        sizes.append(sol.evict(16, cache_info(tt, ids, tu, t), attn_stats(len(tt), g), budget()).idx.numel())
    growth = [b - sizes[0] for b in sizes[1:]]
    share = PROFILE[16]
    assert growth == [int(round(min(144, 36 * k) * share)) for k in range(1, 6)]


def test_missing_metadata_still_returns_valid_budgeted_indices():
    sol, kept, _ = _prefilled()
    tt, ids, tu = build_cache(kept, 1)
    n = len(tt)
    ci = cache_info(tt, ids, tu, 1)
    ci.token_type = None          # no modality info -> plain ranking
    ci.image_id = None
    r = sol.evict(10, ci, attn_stats(n, torch.Generator().manual_seed(6)), budget())
    assert r is not None and r.idx.unique().numel() == r.idx.numel() and int(r.idx.max()) < n
    r2 = sol.evict(11, cache_info(tt, ids, tu, 1), None, budget())  # no attention stats -> recency
    assert r2 is not None and int(r2.idx.max()) == n - 1 and set(range(4)) <= set(r2.idx.tolist())


def test_image_id_zero_for_text_does_not_disable_text_protection():
    sol, kept, _ = _prefilled()
    tt, ids, tu = build_cache(kept, 2, history_relabel=True, text_image_id=0)
    sol.on_new_turn(2, None, budget())
    n = len(tt)
    r = sol.evict(20, cache_info(tt, ids, tu, 2), attn_stats(n, torch.Generator().manual_seed(7)), budget())
    n_text_kept = sum(1 for i in r.idx.tolist() if tt[i] not in ("image", "history"))
    assert n_text_kept > 0
