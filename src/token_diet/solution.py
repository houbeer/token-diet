"""Clean implementation of the winning method behind the competition's hook interface.

This is a readable, modular rewrite of ``submissions/winning/solution.py`` (the exact archive
submitted as #159). It keeps only the code path that the winning configuration exercises:

* ``select("projector", ...)``: content-based visual token selection, with an adaptive budget;
* ``select("llm_layer_k", ...)``: always ``None``; no token is removed inside the LLM;
* ``evict(layer, ...)``: layer-profiled, attention-ranked KV-cache eviction;
* ``on_new_turn(...)``: per-turn state update.

``tests/test_equivalence.py`` checks that, for the winning and uniform configurations, every hook
returns the same indices as the exact archived code on a large set of synthetic inputs. That is an
equivalence test of the hook outputs, not a re-run of the official evaluation.

Configuration keys and their meaning match the archived ``config.yaml``; unknown keys are ignored.
Configurations that request a cut inside the LLM are rejected (use the historical code under
``submissions/history/`` for those).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .cache.eviction import (
    DEFAULT_LAYER_PROFILE,
    EvictionConfig,
    attention_score,
    normalised_profile,
    recency_keep,
    select_entries,
)
from .hooks import ensure_haick
from .pruning.projector import CellCoverageSelector, ProjectorBudget, keep_count
from .routing.richness import TOKENS_PER_TILE, text_richness_level
from .utils.tensor_ops import as_int, types_list

_haick = ensure_haick()
Keep = _haick.Keep

#: The configuration submitted as #159: every key of submissions/winning/config.yaml with an effect,
#: with the same values. The archive also lists in-LLM-cut keys (llm_layer, llm_block, llm_queries,
#: evict_mode and the *llm_keep ratios, all 1.0), which are inert when nothing is cut inside the LLM.
WINNING_CONFIG = dict(
    projector_keep=0.28, small_bonus=0.08, norm_weight=0.15, mem_frac=0.09, kv_keep=0.35,
    kv_min_keep=48, kv_turn_growth=36, kv_sink=4, kv_recent=16, text_share=0.6, cover_frac=0.4,
    w_last=1.0, w_cum=0.5, layer_profile=DEFAULT_LAYER_PROFILE, linear_growth=True, kv_growth_cap=144,
    image_fair=True, fair_with_cover=True, use_true_age=True, safe_history_img=True,
    small_tile_1=0.85, small_tile_3=0.40, small_tile_first_only=True, adapt_mode="proj_adapt",
    rich_lo=10.8, rich_hi=12.6, rich_p_keep=0.42, photo_p_keep=0.28, multi_p_keep=0.35,
)


def _cfg(c: dict, key: str, default, cast=float):
    try:
        v = c.get(key, default)
        return default if v is None else cast(v)
    except Exception:
        return default


@dataclass
class ConversationState:
    """Everything the method remembers between hook calls. No token, hidden state or cache
    entry is ever stored: only counters and per-layer budget sizes."""

    turn: int = 1
    layer_budget: dict = field(default_factory=dict)  # layer -> turn-1 entry budget
    orig_img: int = 0           # image tokens seen this turn BEFORE pruning
    images_this_turn: int = 0   # projector calls since the last turn boundary
    evicted: bool = True        # an eviction happened since the last projector call

    def new_conversation(self):
        self.turn, self.layer_budget, self.orig_img, self.images_this_turn = 1, {}, 0, 0


class TokenDietSolution:
    """Projector-only visual selection + layer-profiled KV eviction (winning #159 method)."""

    # ------------------------------------------------------------------ setup
    def setup(self, model, processor, config, weights_dir=""):
        c = dict(WINNING_CONFIG if config is None else config)
        for key in ("llm_keep", "rich_llm_keep", "photo_llm_keep", "multi_llm_keep"):
            if _cfg(c, key, 1.0) < 1.0:
                raise NotImplementedError(f"{key} < 1 requests a cut inside the LLM; not supported here")
        self.adaptive = str(c.get("adapt_mode", "none")) == "proj_adapt"
        self.p_keep = _cfg(c, "projector_keep", 0.40)
        self.multi_override = _cfg(c, "multi_p_keep_override", 0.0)
        self.rich_lo, self.rich_hi = _cfg(c, "rich_lo", 10.8), _cfg(c, "rich_hi", 12.6)
        self.rich_p_keep = _cfg(c, "rich_p_keep", 0.65)
        self.photo_p_keep = _cfg(c, "photo_p_keep", 0.45)
        self.multi_p_keep = _cfg(c, "multi_p_keep", 0.40)
        self.small_tile_first_only = bool(_cfg(c, "small_tile_first_only", True, bool))
        self.budget = ProjectorBudget(
            small_bonus=_cfg(c, "small_bonus", 0.08),
            small_tile_1=_cfg(c, "small_tile_1", 0.0),
            small_tile_3=_cfg(c, "small_tile_3", 0.0),
        )
        self.selector = CellCoverageSelector(
            contrast_w=_cfg(c, "proj_contrast_w", 0.60),
            distinct_w=_cfg(c, "proj_distinct_w", 0.40),
            norm_w=_cfg(c, "norm_weight", 0.15),
            cell_reserve=_cfg(c, "cell_reserve", 2, int),
        )
        self.kv = EvictionConfig(
            mem_frac=_cfg(c, "mem_frac", 0.095), kv_keep=_cfg(c, "kv_keep", 0.35),
            kv_min_keep=_cfg(c, "kv_min_keep", 48, int), kv_turn_growth=_cfg(c, "kv_turn_growth", 64, int),
            linear_growth=bool(_cfg(c, "linear_growth", False, bool)),
            kv_growth_cap=_cfg(c, "kv_growth_cap", 144, int), kv_sink=_cfg(c, "kv_sink", 4, int),
            kv_recent=_cfg(c, "kv_recent", 16, int), text_share=_cfg(c, "text_share", 0.60),
            cover_frac=_cfg(c, "cover_frac", 0.30), w_last=_cfg(c, "w_last", 1.0), w_cum=_cfg(c, "w_cum", 0.5),
            image_fair=bool(_cfg(c, "image_fair", False, bool)),
            fair_with_cover=bool(_cfg(c, "fair_with_cover", False, bool)),
            use_true_age=bool(_cfg(c, "use_true_age", False, bool)),
            safe_history_img=bool(_cfg(c, "safe_history_img", False, bool)),
            profile=normalised_profile(c.get("layer_profile")),
        )
        self.state = ConversationState()

    # ------------------------------------------------------------------ select
    @torch.no_grad()
    def select(self, stage, tokens, info, budget):
        if stage != "projector":
            return None  # by design: no pruning inside the language model
        try:
            return self._on_projector(tokens, info)
        except Exception:
            return None

    def _on_projector(self, tokens, info):
        st = self.state
        t = as_int(getattr(info, "turn_id", None), 1)
        if t <= 1 and st.evicted:   # first image of a new sample
            st.new_conversation()
        if st.evicted:               # first image of a new turn
            st.images_this_turn = 0
        st.evicted = False
        n = int(tokens.shape[0])
        st.orig_img += n
        first = st.images_this_turn == 0 and t <= 1
        st.images_this_turn += 1
        base = self._base_fraction(tokens, n, first)
        return self._select(tokens, base, allow_small_tile=first or not self.small_tile_first_only)

    def _base_fraction(self, tokens, n: int, first: bool) -> float:
        if self.adaptive:
            if not first:
                return self.multi_p_keep
            whole_tiles = n >= TOKENS_PER_TILE and n % TOKENS_PER_TILE == 0
            level = text_richness_level(tokens, self.rich_lo, self.rich_hi) if whole_tiles else 0.0
            return self.photo_p_keep + level * (self.rich_p_keep - self.photo_p_keep)
        if self.multi_override > 0.0 and not first:
            return self.multi_override
        return self.p_keep

    def _select(self, tokens, base: float, allow_small_tile: bool):
        n = tokens.shape[0]
        if base >= 1.0 or n <= 1:
            return None
        k = keep_count(n, self.budget.fraction(n, base, allow_small_tile))
        if k >= n:
            return None
        return Keep(self.selector.select(tokens, k))

    # ------------------------------------------------------------------ evict
    @torch.no_grad()
    def evict(self, layer, cache_info, attn_stats, budget):
        try:
            return self._evict(layer, cache_info, attn_stats, budget)
        except Exception:
            try:
                idx = recency_keep(cache_info, self._target(layer, cache_info, budget), self.kv.kv_sink)
                return None if idx is None else Keep(idx)
            except Exception:
                return None

    def _evict(self, layer, cache_info, attn_stats, budget):
        n = int(cache_info.length)
        if n <= 0:
            return None
        target = self._target(layer, cache_info, budget)
        if target >= n:
            return None
        score = attention_score(n, attn_stats, cache_info, self.kv)
        if score is None:
            idx = recency_keep(cache_info, target, self.kv.kv_sink)
            return None if idx is None else Keep(idx)
        return Keep(select_entries(n, target, score, cache_info, self.kv))

    def _turn_now(self, cache_info) -> int:
        t = as_int(getattr(cache_info, "turn_id", None))
        if t is None:
            age = getattr(cache_info, "age", None)
            if isinstance(age, torch.Tensor) and age.numel() and int(age.max().item()) == 0:
                t = 1
        if t is None:
            t = self.state.turn
        if t <= 1 and self.state.turn != 1:
            self.state.new_conversation()
        return t

    def _target(self, layer, cache_info, budget) -> int:
        """Entries this layer may keep (see token_diet.cache.eviction for the budget rule)."""
        st, kv = self.state, self.kv
        n = int(cache_info.length)
        turn = self._turn_now(cache_info)
        share = kv.share(layer)
        if turn <= 1 or layer not in st.layer_budget:
            types = types_list(getattr(cache_info, "token_type", None), n)
            if st.orig_img > 0 and types is not None and kv.mem_frac < 1.0:
                n_text = sum(1 for t in types if t != "image")
                target = int(round(kv.mem_frac * share * (n_text + st.orig_img)))
            elif kv.kv_keep < 1.0:
                target = int(round(kv.kv_keep * n))
            else:
                target = n
            target = max(kv.kv_min_keep, target)
            if turn <= 1:
                st.layer_budget[layer] = target
        else:
            grow = min(kv.kv_growth_cap, kv.kv_turn_growth * max(1, turn - 1)) if kv.linear_growth else kv.kv_turn_growth
            target = st.layer_budget[layer] + int(round(grow * share)) + int(round(kv.mem_frac * st.orig_img))
        st.evicted = True
        try:
            cap = budget.kv_cap(layer)
            if cap is not None and math.isfinite(float(cap)) and cap > 0:
                target = min(target, int(cap))
        except Exception:
            pass
        return max(1, min(target, n))

    # ------------------------------------------------------------------ turns
    def on_new_turn(self, turn_id, info, budget):
        st = self.state
        st.images_this_turn = 0
        try:
            st.turn = int(turn_id)
        except Exception:
            st.turn = 2
        st.orig_img = 0
        return None


# The competition runner instantiates a class called ``Solution``.
Solution = TokenDietSolution
