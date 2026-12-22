"""Every shipped config loads, matches its archive where one exists, and runs through the hooks."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from token_diet import WINNING_CONFIG, TokenDietSolution

from .helpers import attn_stats, budget, build_cache, cache_info, image_tokens, projector_info

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").rglob("*.yaml"))


def _load(p: Path) -> dict:
    return yaml.safe_load(p.read_text())


def test_winning_config_equals_the_archived_config():
    archived = _load(ROOT / "submissions/winning/config.yaml")
    assert _load(ROOT / "configs/winning.yaml") == archived
    # WINNING_CONFIG holds every key with an effect, with the archived values ...
    assert {k: archived[k] for k in WINNING_CONFIG} == WINNING_CONFIG
    # ... and leaves out only the in-LLM-cut keys, which are inert because every *llm_keep is 1.0.
    inert = set(archived) - set(WINNING_CONFIG)
    assert inert == {"evict_mode", "llm_block", "llm_keep", "llm_layer", "llm_queries",
                     "multi_llm_keep", "photo_llm_keep", "rich_llm_keep"}
    assert all(archived[k] == 1.0 for k in inert if k.endswith("llm_keep"))


@pytest.mark.skipif(not (ROOT / "submissions/history").exists(),
                    reason="history folder not present (public export without history)")
def test_uniform_b_config_equals_the_archived_final_b_config():
    archived = _load(ROOT / "submissions/history/158_final_b_uniform/config.yaml")
    assert _load(ROOT / "configs/uniform_b.yaml") == archived


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: str(p.relative_to(ROOT)))
def test_config_runs_through_the_hooks(path):
    cfg = {**WINNING_CONFIG, **_load(path)}
    sol = TokenDietSolution()
    sol.setup(None, None, cfg, "")
    g = torch.Generator().manual_seed(0)
    x = image_tokens(3, 12.0, g)
    res = sol.select("projector", x, projector_info(1, 0, x.shape[0]), budget())
    kept = x.shape[0] if res is None else res.idx.numel()
    assert 1 <= kept <= x.shape[0]
    for layer in range(28):
        assert sol.select(f"llm_layer_{layer}", x[:kept], projector_info(1, 0, kept), budget()) is None
    tt, ids, tu = build_cache([kept], 1)
    out = sol.evict(5, cache_info(tt, ids, tu, 1), attn_stats(len(tt), g), budget())
    assert out is None or 0 < out.idx.numel() <= len(tt)


def test_baseline_config_keeps_everything_on_turn_one():
    sol = TokenDietSolution()
    sol.setup(None, None, {**WINNING_CONFIG, **_load(ROOT / "configs/baseline.yaml")}, "")
    g = torch.Generator().manual_seed(1)
    x = image_tokens(7, 12.0, g)
    assert sol.select("projector", x, projector_info(1, 0, x.shape[0]), budget()) is None
    tt, ids, tu = build_cache([x.shape[0]], 1)
    for layer in range(28):
        assert sol.evict(layer, cache_info(tt, ids, tu, 1), attn_stats(len(tt), g), budget()) is None
