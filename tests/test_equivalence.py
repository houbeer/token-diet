"""The clean implementation (src/token_diet) returns exactly what the archived winning code returns.

Both are driven through the same long stream of synthetic hook calls on ONE reused instance each
(as the official runner reuses one Solution across samples): single images of 1-7 tiles across the
text-richness ramp, multi-image prompts, multi-turn dialogues with new images in later turns,
history relabelling, ``image_id`` given as lists or with 0 for text, missing ``turn_id``, missing
attention statistics, per-head statistics and a finite ``kv_cap``. Every ``select`` (projector and
all 28 LLM layers) and every ``evict`` result is compared index for index.
"""
from __future__ import annotations

import math

import pytest
import torch

from token_diet.solution import TokenDietSolution

from .helpers import (HISTORY_DIR, N_LAYERS, WINNING_DIR, attn_stats, budget, build_cache, cache_info,
                      image_tokens, load_config, load_solution_module, projector_info)


def _idx(r):
    return None if r is None else r.idx.tolist()


def _scenarios():
    """(tiles, norms, turns, options) tuples covering the code paths of the winning config."""
    s = []
    for tiles in (1, 2, 3, 4, 5, 7):
        for norm in (9.5, 10.8, 11.7, 12.6, 14.0):
            s.append(((tiles,), (norm,), 1, {}))
    s += [
        ((7, 7), (10.0, 14.0), 1, {}),
        ((7, 3, 1), (14.0, 11.0, 10.0), 1, {}),
        ((5, 5, 5, 5), (12.0,) * 4, 1, {"ids_as_list": True}),
        ((7,), (11.0,), 4, {}),
        ((7,), (14.0,), 5, {"history_relabel": True}),
        ((7, 7), (10.0, 13.0), 3, {"text_image_id": 0}),
        ((3,), (12.0,), 2, {"turn_none": True}),
        ((7,), (10.5,), 3, {"no_attn": True}),
        ((7, 4), (11.5, 13.5), 3, {"per_head": True, "images_turn": [1, 2]}),
        ((7,), (12.2,), 2, {"kv_cap": 64}),
        ((1,), (14.0,), 3, {}),
    ]
    return s


def _drive(sol, scenario, gen_seed: int):
    """Run one sample through ``sol``; return every hook output in call order."""
    tiles, norms, turns, opt = scenario
    g = torch.Generator().manual_seed(gen_seed)
    images_turn = opt.get("images_turn") or [1] * len(tiles)
    bud = budget(opt.get("kv_cap", math.inf))
    out, kept = [], [0] * len(tiles)
    for t in range(1, turns + 1):
        if t > 1:
            sol.on_new_turn(t, NSInfo(t), bud)
        for i, (nt, nm) in enumerate(zip(tiles, norms)):
            if images_turn[i] != t:
                continue
            x = image_tokens(nt, nm, g)
            r = sol.select("projector", x, projector_info(t, i, x.shape[0]), bud)
            out.append(("proj", _idx(r)))
            kept[i] = x.shape[0] if r is None else r.idx.numel()
        shown = [k if images_turn[i] <= t else 0 for i, k in enumerate(kept)]
        tt, ids, tu = build_cache(shown, t, history_relabel=opt.get("history_relabel", False),
                                  text_image_id=opt.get("text_image_id", -1), images_turn=images_turn)
        h = torch.zeros(len(tt), 8)
        llm_info = NSInfo(t, token_type=tt, image_id=torch.tensor(ids), turn_id=torch.tensor(tu))
        for layer in range(N_LAYERS):
            out.append(("llm", _idx(sol.select(f"llm_layer_{layer}", h, llm_info, bud))))
        ci = cache_info(tt, ids, tu, t, ids_as_list=opt.get("ids_as_list", False), turn_none=opt.get("turn_none", False))
        stats = None if opt.get("no_attn") else attn_stats(len(tt), g, per_head=opt.get("per_head", False))
        for layer in range(N_LAYERS):
            out.append(("evict", layer, _idx(sol.evict(layer, ci, stats, bud))))
    return out


class NSInfo:
    def __init__(self, turn, **kw):
        self.turn_id = turn
        self.__dict__.update(kw)


CONFIGS = {"winning_A_adaptive": WINNING_DIR}
if HISTORY_DIR.exists():  # absent in a public export made with --exclude-history
    CONFIGS["uniform_B"] = HISTORY_DIR / "158_final_b_uniform"


@pytest.mark.parametrize("name", list(CONFIGS))
def test_clean_implementation_matches_archived_code(name):
    folder = CONFIGS[name]
    cfg = load_config(folder)
    exact_mod = load_solution_module(folder / "solution.py", f"archived_{name}")
    exact, clean = exact_mod.Solution(), TokenDietSolution()
    exact.setup(None, None, cfg, "")
    clean.setup(None, None, cfg, "")
    n_calls = 0
    # one reused instance per implementation, many samples in sequence (runner behaviour)
    for rep in range(2):
        for j, sc in enumerate(_scenarios()):
            a = _drive(exact, sc, 1000 * rep + j)
            b = _drive(clean, sc, 1000 * rep + j)
            assert a == b, f"divergence in scenario {sc} (rep {rep})"
            n_calls += len(a)
    assert n_calls > 5000
