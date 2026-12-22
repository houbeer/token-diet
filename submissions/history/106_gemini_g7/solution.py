"""HAICK 2026 Token Diet — Team Transformers (Round 6).

Learned-saliency & runner-robust progressive visual compression + DivKV cache eviction.

Key design principles (directly addressing Round 4 & Round 5 official failures):
1. ZERO llm_layer_0 pruning: Layer 0 always processes 100% of tokens entering the LLM,
   so the method does not depend on official-runner `short` (DynamicCache.get_seq_length()
   defaulting to layer 0) and `compact0` position-renumbering conventions.
2. Learned visual TokenScorer (tiny 2-layer MLP, ~66K params = 0.007% of base model,
   trained exclusively on the official training split): predicts late-layer visual token
   salience directly from projected features (+ optional layer-1 hidden states).
3. Runner-robust schedules:
   - `fixed_proj`      : projector TokenScorer + llm_layer_3 (identical hook contract to #63 r3a).
   - `safe_delay_proj` : projector TokenScorer with adaptive budget (rich -> L13, photo -> L3);
                         zero llm_layer_0 / llm_layer_1 cuts, zero position-gap risk.
   - `l1_gapped`       : defers only single-image text/chart-rich turn-1 first image to
                         llm_layer_1 (preserving exact 2D gapped RoPE positions while keeping
                         layer 0 full so `next_pos == len(layer_0_prefill)` always holds) -> L13.
4. Multi-image & multi-turn protection:
   - Never defers images after the first or on turns >= 2. `l1_gapped` may defer a text-rich FIRST image
     of a several-image prompt (the projector hook cannot know that more images follow).
   - Never crushes natural photos below ~14-15% final retention (fixing Folio Line's 0.25 photo
     collapse on both single-image photos and single-image multi-turn conversations).
   - Preserves spatial coverage floor (`block` guarantee) at L13 so Turn-2+ document queries
     retain page-wide context.
   - Defensive DivKV eviction: handles None image_ids, Turn-2+ `history` relabeling, optional
     true-age exposure normalization, and multi-turn memory-cap calibration.

With all R6 switches disabled, this code reproduces #63 r3a indices identically.
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from haick import Keep, Merge  # noqa: F401


def _cfg(c, k, d, cast=float):
    try:
        v = c.get(k, d)
        return d if v is None else cast(v)
    except Exception:
        return d


def _as_int(x, default=None):
    try:
        if x is None:
            return default
        if isinstance(x, torch.Tensor):
            return int(x.max().item()) if x.numel() else default
        if isinstance(x, (list, tuple)):
            vals = [int(v) for v in x if v is not None]
            return max(vals) if vals else default
        return int(x)
    except Exception:
        return default


def _z(x):
    return ((x - x.mean()) / x.std(unbiased=False).clamp_min(1e-5)).clamp(-3.0, 3.0)


def _top_sorted(score, k):
    k = max(0, min(int(k), score.numel()))
    if k == 0:
        return torch.empty(0, dtype=torch.long, device=score.device)
    return torch.sort(torch.topk(score, k, sorted=False).indices).values


def _block_winners(score, block):
    n = score.numel()
    pad = (-n) % block
    s = F.pad(score, (0, pad), value=-float("inf")).view(-1, block)
    return s.argmax(1) + block * torch.arange(s.shape[0], device=score.device)


def _types_list(tt, n):
    if isinstance(tt, (list, tuple)) and len(tt) == n and all(isinstance(t, str) for t in tt):
        return list(tt)
    return None


def _parse_ids(raw, n, dev):
    """Safely parse image_id / turn_id even when non-image positions are encoded as None."""
    if raw is None:
        return None
    try:
        if isinstance(raw, torch.Tensor):
            t = raw.to(dev).reshape(-1).long()
            return t if t.numel() == n else None
        if isinstance(raw, (list, tuple)) and len(raw) == n:
            return torch.tensor([-1 if v is None else int(v) for v in raw], dtype=torch.long, device=dev)
    except Exception:
        return None
    return None


def _token_features(tokens):
    """Build legal 1029-dim per-token features from visual tokens [n, d] (d=1024)."""
    n, d = tokens.shape
    xf = tokens.float()
    norm = xf.norm(dim=-1, keepdim=True)
    u = xf / norm.clamp_min(1e-8)
    ov_n = min(256, n)
    ov_norm = float(norm[-ov_n:].mean())
    is_ov = torch.zeros(n, 1, device=tokens.device, dtype=torch.float32)
    is_ov[-ov_n:] = 1.0
    g_mean = F.normalize(u.mean(0, keepdim=True), dim=-1)
    g_dist = (1.0 - (u * g_mean).sum(-1, keepdim=True))
    if n % 256 == 0:
        u_tile = u.view(-1, 256, d)
        t_mean = F.normalize(u_tile.mean(1, keepdim=True), dim=-1)
        t_dist = (1.0 - (u_tile * t_mean).sum(-1)).reshape(n, 1)
    else:
        t_dist = g_dist
    norm_z = ((norm - norm.mean()) / norm.std(unbiased=False).clamp_min(1e-5)).clamp(-3.0, 3.0)
    photo_ov = is_ov * max(0.0, min(1.0, (ov_norm - 11.0) / 2.0))
    return torch.cat([u, norm_z, g_dist, t_dist, is_ov, photo_ov], dim=-1)


class TokenScorer(nn.Module):
    """Lightweight visual token saliency MLP: [n, in_dim] -> [n]."""

    def __init__(self, in_dim: int = 1029, hidden: int = 64):
        super().__init__()
        if hidden > 0:
            self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
        else:
            self.net = nn.Linear(in_dim, 1)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _load_scorer(weights_dir, filename, device):
    if not weights_dir or not filename:
        return None
    path = os.path.join(str(weights_dir), filename)
    if not os.path.isfile(path):
        return None
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    if "net.weight" in state:
        in_dim = int(state["net.weight"].shape[1])
        hidden = 0
    else:
        in_dim = int(state["net.0.weight"].shape[1])
        hidden = int(state["net.0.weight"].shape[0])
    m = TokenScorer(in_dim=in_dim, hidden=hidden)
    m.load_state_dict({k: v.float() for k, v in state.items()})
    return m.to(device=device, dtype=torch.float32).eval()


def _queries(types, last, tail_count, body_count):
    prompt = [i for i in range(last + 1, len(types)) if types[i] == "prompt"]
    tail = prompt[-tail_count:]
    if body_count <= 0:
        return tail, 0
    body = prompt[2:-(tail_count + 5)] or prompt[:-tail_count]
    if len(body) > body_count:
        first = body_count // 2
        body = body[:first] + [
            body[first + (2 * i + 1) * (len(body) - first) // (2 * (body_count - first))]
            for i in range(body_count - first)
        ]
    return body + tail, len(body)


def _relevance(att, count):
    tail = att[count:].mean(0)
    tail = tail / tail.mean().clamp_min(1e-12)
    if not count:
        return tail
    body = att[:count]
    mass = body.sum(1, keepdim=True)
    density = body / mass.clamp_min(1e-12) * body.size(1)
    weight = (mass / mass.mean().clamp_min(1e-12)).clamp(0, 3).sqrt()
    weight = weight / weight.sum().clamp_min(1e-12)
    pooled = (density * weight).sum(0)
    return 0.45 * tail + 0.55 * pooled


class Solution:
    # ------------------------------------------------------------------ setup
    def setup(self, model, processor, config, weights_dir):
        c = config or {}
        # Base r3a visual parameters
        self.p_keep = _cfg(c, "projector_keep", 0.40)
        self.p_small_bonus = _cfg(c, "small_bonus", 0.08)
        self.p_norm_w = _cfg(c, "norm_weight", 0.15)
        self.llm_layer = _cfg(c, "llm_layer", 3, int)
        self.llm_keep = _cfg(c, "llm_keep", 1.0)
        self.llm_block = _cfg(c, "llm_block", 16, int)
        self.llm_queries = _cfg(c, "llm_queries", 8, int)
        self.body_queries = _cfg(c, "body_queries", 0, int)
        self.comp_target = _cfg(c, "comp_target", 0.0)
        self.llm_keep_max = _cfg(c, "llm_keep_max", 0.80)

        # Round 6 visual schedule & learned scorer parameters
        self.schedule_mode = str(c.get("schedule_mode", "fixed_proj"))   # fixed_proj | safe_delay_proj | l1_gapped
        self.scorer_mode = str(c.get("scorer_mode", "r3a"))              # r3a | heur_v2 | learned
        self.cell_reserve = _cfg(c, "cell_reserve", 2, int)              # 2 for r3a, 1 for learned
        # l1_gapped only. "" = score the first image from its layer-1 states; "r3a" = choose with the r3a
        # score on the projected features (all still live then) and apply that choice before layer 1.
        self.deferred_scorer = str(c.get("deferred_scorer") or "")
        self.rich_lo = _cfg(c, "rich_lo", 11.0)
        self.rich_hi = _cfg(c, "rich_hi", 12.6)
        self.rich_layer = _cfg(c, "rich_layer", 13, int)
        self.rich_first = _cfg(c, "rich_first", 0.52)                    # early keep at level=1
        self.rich_late_0 = _cfg(c, "rich_late_0", 0.32)                  # late survivor keep at level->0
        self.rich_late_1 = _cfg(c, "rich_late_1", 0.26)                  # late survivor keep at level=1
        self.rich_block = _cfg(c, "rich_block", 12, int)                 # spatial coverage floor at rich_layer
        self.photo_p_keep = _cfg(c, "photo_p_keep", 0.30)                # photo projector keep
        self.photo_llm_keep = _cfg(c, "photo_llm_keep", 0.50)            # photo layer-3 keep (30%*50%=15% final!)
        self.multi_p_keep = _cfg(c, "multi_p_keep", 0.40)                # multi-image / turn>=2 projector keep
        self.l1_attn_w = _cfg(c, "l1_attn_w", 0.0)                       # optional L1 Q/K blend weight

        # KV cache parameters (r3a defaults + R6 enhancements)
        self.mem_frac = _cfg(c, "mem_frac", 0.095)
        self.kv_keep = _cfg(c, "kv_keep", 0.35)
        self.kv_min_keep = _cfg(c, "kv_min_keep", 48, int)
        self.kv_turn_growth = _cfg(c, "kv_turn_growth", 64, int)
        self.linear_growth = bool(_cfg(c, "linear_growth", False, bool))
        self.kv_growth_cap = _cfg(c, "kv_growth_cap", 128, int)
        self.kv_sink = _cfg(c, "kv_sink", 4, int)
        self.kv_recent = _cfg(c, "kv_recent", 16, int)
        self.text_share = _cfg(c, "text_share", 0.60)
        self.cover_frac = _cfg(c, "cover_frac", 0.30)
        self.w_last = _cfg(c, "w_last", 1.0)
        self.w_cum = _cfg(c, "w_cum", 0.5)
        self.evict_mode = c.get("evict_mode", "v2")
        self.image_fair = bool(_cfg(c, "image_fair", False, bool))
        self.use_true_age = bool(_cfg(c, "use_true_age", False, bool))
        self.history_img_safe = bool(_cfg(c, "history_img_safe", True, bool))
        try:
            p = [float(x) for x in (c.get("layer_profile") or [])]
            m = sum(p) / len(p) if p else 0.0
            self.profile = [x / m for x in p] if m > 0 else []
        except Exception:
            self.profile = []
        self.mem_late = _cfg(c, "mem_late", 0.0)

        # Per-conversation state (no discarded features ever stored!)
        self._conv_tokens = 0
        self._turn = 1
        self._layer_budget = {}
        self._orig_img = 0
        self._evicted = True
        self._clear_turn_visual()

        # Read-only frozen LM references & optional learned scorer
        dev = next(model.parameters()).device
        self._lm = None
        try:
            if self.llm_keep < 1.0 or self.schedule_mode != "fixed_proj":
                self._lm = self._find_lm(model)
                from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
                self._rope = apply_rotary_pos_emb
        except Exception:
            self._lm = None

        self._proj_scorer = None
        self._l1_scorer = None
        if self.scorer_mode == "learned":
            self._proj_scorer = _load_scorer(weights_dir, c.get("proj_scorer_file", "token_scorer_proj.safetensors"), dev)
            self._l1_scorer = _load_scorer(weights_dir, c.get("l1_scorer_file", "token_scorer_l1.safetensors"), dev)

    @staticmethod
    def _find_lm(model):
        for path in ("model.language_model", "language_model.model", "language_model", "model.model", "model"):
            obj = model
            try:
                for p in path.split("."):
                    obj = getattr(obj, p)
            except AttributeError:
                continue
            if hasattr(obj, "layers") and hasattr(obj, "rotary_emb"):
                return obj
        return None

    def _clear_turn_visual(self):
        self._img_levels = []     # list of (n_orig, n_kept_proj, level, deferred_bool)
        self._positions = None    # surviving RoPE coords after an L1 cut (only live indices!)
        self._plan = None         # {layer_idx: (keep_frac, block, use_gapped_pos)}
        self._planned = None      # indices chosen at the projector for the layer-1 cut (one prompt only)

    # ------------------------------------------------------------------ select
    @torch.no_grad()
    def select(self, stage, tokens, info, budget):
        if stage == "projector":
            try:
                return self._on_projector(tokens, info)
            except Exception:
                return None
        if not stage.startswith("llm_layer_"):
            return None
        try:
            li = int(stage.rsplit("_", 1)[1])
        except Exception:
            return None
        # CRITICAL SAFETY RULE: NEVER prune at llm_layer_0!
        if li == 0:
            return None
        try:
            return self._on_llm_layer(li, tokens, info)
        except Exception:
            return None

    def _rich_level(self, tokens):
        if self.rich_hi <= self.rich_lo or tokens.shape[0] < 256:
            return 0.0
        ov_norm = float(tokens[-256:].float().norm(dim=-1).mean())
        return max(0.0, min(1.0, (self.rich_hi - ov_norm) / (self.rich_hi - self.rich_lo)))

    def _on_projector(self, tokens, info):
        t = _as_int(getattr(info, "turn_id", None), self._turn)
        if t <= 1 and self._evicted:
            self._new_conversation()
        if self._evicted:
            self._clear_turn_visual()
        self._evicted = False
        n = int(tokens.shape[0])
        self._orig_img += n
        is_first_img = (len(self._img_levels) == 0) and (t <= 1)

        if self.schedule_mode == "fixed_proj":
            r = self._select_early(tokens, self.p_keep, use_l1=False)
            m = n if r is None else int(r.idx.numel())
            self._img_levels.append((n, m, 0.0, False))
            return r

        level = self._rich_level(tokens) if (is_first_img and n >= 256 and n % 256 == 0) else 0.0

        if self.schedule_mode == "safe_delay_proj":
            if not is_first_img:
                # 2nd+ image of multi-image prompt or turn >= 2: standard compact budget
                r = self._select_early(tokens, self.multi_p_keep, use_l1=False)
                m = n if r is None else int(r.idx.numel())
                self._img_levels.append((n, m, 0.0, False))
                return r
            if level > 0.0:
                frac = self.photo_p_keep + level * (self.rich_first - self.photo_p_keep)
            else:
                frac = self.photo_p_keep
            r = self._select_early(tokens, frac, use_l1=False)
            m = n if r is None else int(r.idx.numel())
            self._img_levels.append((n, m, level, False))
            return r

        if self.schedule_mode == "l1_gapped":
            if is_first_img and level > 0.0 and self._lm is not None:
                # Defer ONLY image 0 of turn 1 when rich -> cut at llm_layer_1 (NOT layer 0!)
                self._img_levels.append((n, n, level, True))
                if self.deferred_scorer == "r3a":
                    first = self.photo_p_keep + level * (self.rich_first - self.photo_p_keep)
                    self._planned = (self._select_early(tokens, first, r3a=True),
                                     self._select_early(tokens, self.multi_p_keep, r3a=True))
                return None
            frac = self.photo_p_keep if is_first_img else self.multi_p_keep
            r = self._select_early(tokens, frac, use_l1=False)
            m = n if r is None else int(r.idx.numel())
            self._img_levels.append((n, m, 0.0, False))
            return r

        return None

    def _score_tokens(self, tokens, use_l1=False):
        n = int(tokens.shape[0])
        if self.scorer_mode == "learned":
            scorer = self._l1_scorer if (use_l1 and self._l1_scorer is not None) else self._proj_scorer
            if scorer is not None:
                feats = _token_features(tokens)
                dev = next(scorer.parameters()).device
                if feats.device != dev:
                    scorer = scorer.to(feats.device)
                return scorer(feats)
        if self.scorer_mode == "heur_v2":
            xf = tokens.float()
            size = xf.norm(dim=-1)
            u = F.normalize(xf, dim=-1)
            ov_n = min(256, n)
            ov_norm = float(size[-ov_n:].mean())
            photo_w = max(0.0, min(1.0, (ov_norm - 11.0) / 2.0))
            if n % 256 == 0:
                grid = torch.arange(n, device=tokens.device).view(-1, 4, 4, 4, 4).transpose(2, 3).reshape(-1, 16)
                cu = u[grid]
                contrast = 1.0 - (cu * F.normalize(cu.mean(1, keepdim=True), dim=-1)).sum(-1)
                ut = u.view(-1, 256, xf.shape[1])
                t_dist = (1.0 - (ut * F.normalize(ut.mean(1, keepdim=True), dim=-1)).sum(-1)).flatten()
                s = torch.zeros(n, device=tokens.device)
                s[grid.flatten()] = (0.55 * _z(contrast) + 0.45 * _z(t_dist[grid]) - 0.10 * _z(size[grid])).flatten()
            else:
                s = _z(1.0 - u @ F.normalize(u.mean(0), dim=0)) - 0.10 * _z(size)
            if photo_w > 0.0 and n > 256:
                s[-256:] = s[-256:] + 0.9 * photo_w
            return s
        return None  # r3a default handled in _select_early

    def _select_early(self, tokens, p_keep, use_l1=False, extra_score=None, r3a=False):
        n = int(tokens.shape[0])
        if p_keep >= 1.0 or n <= 1:
            return None
        frac = min(1.0, p_keep + self.p_small_bonus * max(0.0, 1.0 - n / 1024.0))
        k = max(1, int(n * frac))
        if k >= n:
            return None

        custom_s = None if r3a else self._score_tokens(tokens, use_l1=use_l1)
        if custom_s is not None:
            if extra_score is not None:
                custom_s = _z(custom_s) + extra_score
            if n % 256 == 0 and self.cell_reserve > 0:
                grid = torch.arange(n, device=tokens.device).view(-1, 4, 4, 4, 4).transpose(2, 3).reshape(-1, 16)
                sg = custom_s[grid].clone()
                reserve = min(self.cell_reserve, k // max(1, grid.shape[0]))
                if reserve > 0:
                    top = torch.topk(sg, reserve, dim=1).indices
                    sg = sg.scatter(1, top, float("inf"))
                chosen = _top_sorted(sg.flatten(), max(k, grid.shape[0] * reserve))
                return Keep(torch.sort(grid.flatten()[chosen]).values)
            if n % 256 != 0:
                s = custom_s.clone()
                s[_block_winners(s, 16)] = float("inf")
                return Keep(_top_sorted(s, max(k, (n + 15) // 16)))
            return Keep(_top_sorted(custom_s, k))

        # Exact r3a projector scoring (bit-for-bit parity!)
        x = tokens.float()
        size = x.norm(dim=-1)
        u = F.normalize(x, dim=-1)
        if n % 256:
            s = _z(1.0 - u @ F.normalize(u.mean(0), dim=0)) + self.p_norm_w * _z(size)
            s = s.clone()
            s[_block_winners(s, 16)] = float("inf")
            return Keep(_top_sorted(s, max(k, (n + 15) // 16)))
        grid = torch.arange(n, device=tokens.device).view(-1, 4, 4, 4, 4).transpose(2, 3).reshape(-1, 16)
        cu = u[grid]
        contrast = 1.0 - (cu * F.normalize(cu.mean(1, keepdim=True), dim=-1)).sum(-1)
        distinct = 1.0 - (cu * F.normalize(u.mean(0), dim=0)).sum(-1)
        score = 0.6 * _z(contrast) + 0.4 * _z(distinct) + self.p_norm_w * _z(size[grid])
        reserve = 2 if k >= 2 * grid.shape[0] else 1
        top = torch.topk(score, reserve, dim=1).indices
        score = score.scatter(1, top, float("inf"))
        chosen = _top_sorted(score.flatten(), max(k, grid.shape[0] * reserve))
        return Keep(torch.sort(grid.flatten()[chosen]).values)

    def _find_spans(self, types):
        spans, start = [], None
        for i, t in enumerate(types + ["<end>"]):
            if t == "image" and start is None:
                start = i
            elif t != "image" and start is not None:
                spans.append((start, i))
                start = None
        return spans

    def _on_llm_layer(self, li, h, info):
        if self.schedule_mode == "fixed_proj":
            if self.llm_keep < 1.0 and li == self.llm_layer:
                return self._select_llm(h, info, li, self.llm_keep, self.llm_block, use_gapped_pos=False)
            return None

        # Handle layer 1 (for l1_gapped) and planning
        if li == 1 and self.schedule_mode == "l1_gapped":
            if any(d for _, _, _, d in self._img_levels):
                return self._do_l1_cut(h, info)
            return None

        # Lazy plan build on first active pruning layer if not yet built
        if self._plan is None and li in (self.llm_layer, self.rich_layer):
            types = _types_list(getattr(info, "token_type", None), h.shape[0])
            if types is None:
                return None
            spans = self._find_spans(types)
            if not spans:
                return None
            single = (len(spans) == 1) and (len(self._img_levels) == 1) and (self._turn <= 1)
            level = self._img_levels[0][2] if single else 0.0
            deferred = any(d for _, _, _, d in self._img_levels)
            if deferred:
                # Fallback if llm_layer_1 was not called by the runner
                eff_keep = self.p_keep * self.llm_keep
                self._img_levels = [(n, m, lv, False) for n, m, lv, _ in self._img_levels]
                self._plan = {self.llm_layer: (eff_keep, self.llm_block, False)}
            elif single and level > 0.0:
                late = self.rich_late_0 + level * (self.rich_late_1 - self.rich_late_0)
                self._plan = {self.rich_layer: (late, self.rich_block, False)}
            elif single:
                self._plan = {self.llm_layer: (self.photo_llm_keep, self.llm_block, False)}
            else:
                self._plan = {self.llm_layer: (self.llm_keep, self.llm_block, False)}

        if self._plan and li in self._plan:
            keep_frac, blk, use_gap = self._plan.pop(li)
            res = self._select_llm(h, info, li, keep_frac, blk, use_gapped_pos=use_gap)
            if not self._plan:
                self._positions = None
            return res
        return None

    def _do_l1_cut(self, h, info):
        """Perform the deferred first cut before LLM layer 1 (layer 0 ran on 100% of tokens!)."""
        types = _types_list(getattr(info, "token_type", None), h.shape[0])
        if types is None:
            return None
        spans = self._find_spans(types)
        if not spans or len(spans) != len(self._img_levels):
            return None
        single = len(spans) == 1
        a, b = spans[0]
        n0, m0, level, deferred = self._img_levels[0]
        if not deferred or (b - a) != n0:
            return None

        planned, self._planned = self._planned, None
        extra = None
        if self.l1_attn_w > 0.0 and single and self._lm is not None:
            # Optional blend with layer-1 question attention
            p_att = self._layer_attn(h, types, 1, use_gapped_pos=False)
            if p_att is not None:
                extra = self.l1_attn_w * _z(p_att[a:b])

        if single:
            first_frac = self.photo_p_keep + level * (self.rich_first - self.photo_p_keep)
            r = planned[0] if planned else self._select_early(h[a:b], first_frac, use_l1=True, extra_score=extra)
            late = self.rich_late_0 + level * (self.rich_late_1 - self.rich_late_0)
            self._plan = {self.rich_layer: (late, self.rich_block, True)}
        else:
            # Turned out to be multi-image: restore standard multi_p_keep on image 0 at L1
            r = planned[1] if planned else self._select_early(h[a:b], self.multi_p_keep, use_l1=True)
            self._plan = {self.llm_layer: (self.llm_keep, self.llm_block, True)}

        self._img_levels = [(n, m, lv, False) for n, m, lv, _ in self._img_levels]
        if r is None:
            self._positions = torch.arange(h.shape[0], device=h.device)
            return None
        pos = torch.arange(h.shape[0], device=h.device)
        idx = torch.cat([pos[:a], a + r.idx, pos[b:]])
        self._positions = idx.clone()
        return Keep(idx)

    def _layer_attn(self, h, types, depth, use_gapped_pos=False):
        if self._lm is None:
            return None
        n = h.shape[0]
        img_pos = [i for i, t in enumerate(types) if t == "image"]
        if not img_pos:
            return None
        last_img = img_pos[-1]
        q_idx = [i for i in range(last_img + 1, n) if types[i] != "image"][-self.llm_queries:]
        if not q_idx:
            q_idx = [n - 1]
        layer = self._lm.layers[depth]
        attn = layer.self_attn
        hd = attn.head_dim
        x = layer.input_layernorm(h)
        qi = torch.tensor(q_idx, device=h.device)
        q = attn.q_norm(attn.q_proj(x[qi]).view(len(q_idx), -1, hd)).transpose(0, 1)
        k = attn.k_norm(attn.k_proj(x).view(n, -1, hd)).transpose(0, 1)
        pos = torch.arange(n, device=h.device)
        rpos = self._positions if (use_gapped_pos and self._positions is not None and self._positions.numel() == n) else pos
        cos, sin = self._lm.rotary_emb(x[None], rpos[None])
        _, k = self._rope(k[None], k[None], cos, sin)
        q, _ = self._rope(q[None], q[None], cos[:, qi], sin[:, qi])
        q, k = q[0], k[0]
        k = k.repeat_interleave(q.shape[0] // k.shape[0], 0)
        sc = torch.matmul(q.float(), k.float().transpose(1, 2)) * (hd ** -0.5)
        sc = sc.masked_fill(pos[None, None, :] > qi[None, :, None], float("-inf"))
        return torch.softmax(sc, -1).mean((0, 1))

    def _select_llm(self, h, info, depth, base_keep, block, use_gapped_pos=False):
        types = _types_list(getattr(info, "token_type", None), h.shape[0])
        if types is None or self._lm is None:
            return None
        n = h.shape[0]
        is_img = torch.tensor([t == "image" for t in types], device=h.device)
        n_img = int(is_img.sum())
        if n_img < 32:
            return None
        img_pos = [i for i, t in enumerate(types) if t == "image"]
        last_img = img_pos[-1]
        one_span = self.body_queries > 0 and (last_img - img_pos[0] + 1 == len(img_pos))
        q_idx, body = (
            _queries(types, last_img, self.llm_queries, self.body_queries)
            if one_span
            else ([i for i in range(last_img + 1, n) if types[i] != "image"][-self.llm_queries:], 0)
        )
        if not q_idx:
            q_idx = [n - 1]
        layer = self._lm.layers[depth]
        attn = layer.self_attn
        hd = attn.head_dim
        x = layer.input_layernorm(h)
        qi = torch.tensor(q_idx, device=h.device)
        q = attn.q_norm(attn.q_proj(x[qi]).view(len(q_idx), -1, hd)).transpose(0, 1)
        k = attn.k_norm(attn.k_proj(x).view(n, -1, hd)).transpose(0, 1)
        pos = torch.arange(n, device=h.device)
        rpos = self._positions if (use_gapped_pos and self._positions is not None and self._positions.numel() == n) else pos
        cos, sin = self._lm.rotary_emb(x[None], rpos[None])
        _, k = self._rope(k[None], k[None], cos, sin)
        q, _ = self._rope(q[None], q[None], cos[:, qi], sin[:, qi])
        q, k = q[0], k[0]
        k = k.repeat_interleave(q.shape[0] // k.shape[0], 0)
        sc = torch.matmul(q.float(), k.float().transpose(1, 2)) * (hd ** -0.5)
        sc = sc.masked_fill(pos[None, None, :] > qi[None, :, None], float("-inf"))

        if one_span:
            a, b = img_pos[0], last_img + 1
            score = _relevance(sc.softmax(-1).mean(0)[:, a:b], body)
            m = b - a
            kk = max(math.ceil(m / block), math.ceil(m * base_keep))
            if kk >= m:
                return None
            score[_block_winners(score, block)] = float("inf")
            return Keep(torch.cat([pos[:a], a + _top_sorted(score, kk), pos[b:]]))

        p = torch.softmax(sc, -1).mean((0, 1))
        keep_parts = [torch.nonzero(~is_img).flatten()]
        spans = self._find_spans(types)
        llm_keep = self._budget_keep(n, n_img, depth, base_keep) if (len(spans) > 1 and self.comp_target > 0) else base_keep
        for a, b in spans:
            s = p[a:b].clone()
            m = b - a
            kk = max((m + block - 1) // block, int(math.ceil(m * llm_keep)))
            if kk >= m:
                keep_parts.append(torch.arange(a, b, device=h.device))
                continue
            s[_block_winners(s, block)] = float("inf")
            keep_parts.append(a + _top_sorted(s, kk))
        return Keep(torch.sort(torch.cat(keep_parts)).values)

    def _budget_keep(self, n, n_img, at, base_keep):
        layer, L = self._lm.layers[at], len(self._lm.layers)
        lin = 2.0 * sum(p.numel() for p in layer.parameters() if p.dim() == 2)
        quad = 4.0 * layer.self_attn.q_proj.weight.shape[0]
        text = n - n_img
        full = text + max(self._orig_img, n_img)
        cost = lambda x: lin * x + quad * x * x  # noqa: E731
        left = (self.comp_target * L * cost(full) - at * cost(n)) / max(1, L - at)
        if left <= 0:
            return base_keep
        m = (-lin + math.sqrt(lin * lin + 4.0 * quad * left)) / (2.0 * quad) - text
        return min(self.llm_keep_max, max(base_keep, m / max(1, n_img)))

    # ------------------------------------------------------------------ evict
    @torch.no_grad()
    def evict(self, layer, cache_info, attn_stats, budget):
        try:
            return self._evict(layer, cache_info, attn_stats, budget)
        except Exception:
            try:
                return self._evict_recency(cache_info, self._target(layer, cache_info, budget))
            except Exception:
                return None

    def _turn_now(self, cache_info):
        t = _as_int(getattr(cache_info, "turn_id", None))
        if t is None:
            age = getattr(cache_info, "age", None)
            if isinstance(age, torch.Tensor) and age.numel() and int(age.max().item()) == 0:
                t = 1
        if t is None:
            t = self._turn
        if t <= 1 and self._turn != 1:
            self._new_conversation()
        return t

    def _target(self, layer, cache_info, budget):
        n = int(cache_info.length)
        turn = self._turn_now(cache_info)
        if turn <= 1 or layer not in self._layer_budget:
            types = _types_list(getattr(cache_info, "token_type", None), n)
            if self._orig_img > 0 and types is not None and self.mem_frac < 1.0:
                n_text = sum(1 for t in types if t != "image")
                if turn <= 1:
                    self._conv_tokens = n_text + self._orig_img
                target = int(round(self.mem_frac * self._share(layer) * (n_text + self._orig_img)))
            elif self.kv_keep < 1.0:
                target = int(round(self.kv_keep * n))
            else:
                target = n
            target = max(self.kv_min_keep, target)
            if turn <= 1:
                self._layer_budget[layer] = target
        else:
            if self.mem_late > 0 and self._conv_tokens > 0:
                target = max(self.kv_min_keep, int(round(self.mem_late * self._share(layer) * self._conv_tokens)))
            else:
                target = self._layer_budget[layer]
            if self.linear_growth:
                grow = min(self.kv_growth_cap, self.kv_turn_growth * max(1, turn - 1))
            else:
                grow = self.kv_turn_growth
            target += int(round(grow * self._share(layer))) + int(round(self.mem_frac * self._orig_img))
        self._evicted = True
        try:
            cap = budget.kv_cap(layer)
            if cap is not None and math.isfinite(float(cap)) and cap >= 0:
                target = min(target, int(cap))
        except Exception:
            pass
        return max(0, min(target, n))

    def _share(self, layer):
        return self.profile[layer] if 0 <= layer < len(self.profile) else 1.0

    def _attn_score(self, n, attn_stats, cache_info=None):
        if attn_stats is None:
            return None
        parts = []
        last = getattr(attn_stats, "last", None)
        cum = getattr(attn_stats, "cumulative", None)
        if isinstance(last, torch.Tensor) and last.numel() >= n:
            parts.append((self.w_last, last.reshape(-1, n).float().mean(0) if last.dim() > 1 else last.float()[:n]))
        if isinstance(cum, torch.Tensor) and cum.numel() >= n:
            c = cum.reshape(-1, n).float().mean(0) if cum.dim() > 1 else cum.float()[:n]
            denom = torch.arange(n, 0, -1, device=c.device, dtype=c.dtype)
            if self.use_true_age and cache_info is not None:
                age = getattr(cache_info, "age", None)
                if isinstance(age, torch.Tensor) and age.numel() == n:
                    denom = denom + age.to(device=c.device, dtype=c.dtype).clamp_min(0)
            parts.append((self.w_cum, c / denom))
        if not parts:
            return None
        score = 0
        for w, s in parts:
            s = torch.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0)
            tot = s.sum()
            score = score + w * (s / tot if float(tot) > 0 else s)
        return score

    def _evict(self, layer, cache_info, attn_stats, budget):
        n = int(cache_info.length)
        if n <= 0:
            return None
        target = self._target(layer, cache_info, budget)
        if target >= n:
            return None
        if target <= 0:
            return Keep(torch.empty(0, dtype=torch.long))
        score = self._attn_score(n, attn_stats, cache_info)
        if score is None:
            return self._evict_recency(cache_info, target)
        dev = score.device
        big = float("inf")
        types = _types_list(getattr(cache_info, "token_type", None), n)
        pos = torch.arange(n, device=dev)
        forced = (pos < min(self.kv_sink, target)) | (pos >= n - min(self.kv_recent, target))
        if self.evict_mode != "v2" or types is None:
            s = score.clone()
            s[forced] = big
            return Keep(_top_sorted(s, target))
        n_forced = int(forced.sum())
        if n_forced > target:
            return Keep(pos[n - target:])

        # Detect image entries robustly even if an official runner relabels turn-1 images as 'history'
        is_img = torch.tensor([t == "image" for t in types], device=dev)
        if self.history_img_safe:
            ids_t = _parse_ids(getattr(cache_info, "image_id", None), n, dev)
            if ids_t is not None:
                is_img = is_img | (ids_t >= 0)

        # 1) Protect text up to text_share of target
        text_cand = ~is_img & ~forced
        n_text = min(int(text_cand.sum()), max(0, int(self.text_share * target) - n_forced), target - n_forced)
        keep_text = _top_sorted(score.masked_fill(~text_cand, -big), n_text) if n_text > 0 else pos[:0]

        # 2) Image entries: fair per-image quota (if multi-image) or coverage-protected attention
        img_budget = target - n_forced - keep_text.numel()
        img_idx = torch.nonzero(is_img & ~forced).flatten()
        if img_budget > 0 and img_idx.numel() > img_budget:
            si = score[img_idx].clone()
            fair = None
            if self.image_fair:
                try:
                    fair = self._fair_shares(si, img_idx, cache_info, img_budget)
                except Exception:
                    fair = None
            if fair is not None:
                si[fair] = big
            n_cover = int(self.cover_frac * img_budget) if fair is None else 0
            if n_cover > 0:
                si[_block_winners(si, max(1, math.ceil(img_idx.numel() / n_cover)))] = big
            keep_img = img_idx[_top_sorted(si, img_budget)]
        elif img_budget > 0:
            keep_img = img_idx
        else:
            keep_img = pos[:0]

        keep = torch.cat([torch.nonzero(forced).flatten(), keep_text, keep_img])
        left = target - keep.numel()
        if left > 0:
            rest = torch.ones(n, dtype=torch.bool, device=dev)
            rest[keep] = False
            keep = torch.cat([keep, _top_sorted(score.masked_fill(~rest, -big), min(left, int(rest.sum())))])
        return Keep(torch.sort(keep).values)

    @staticmethod
    def _fair_shares(si, img_idx, cache_info, img_budget):
        n, dev = int(cache_info.length), si.device
        ids = _parse_ids(getattr(cache_info, "image_id", None), n, dev)
        if ids is None:
            return None
        key = ids[img_idx]
        if int((key >= 0).sum()) < 2:
            return None
        turn = _parse_ids(getattr(cache_info, "turn_id", None), n, dev)
        if turn is not None:
            key = key + 1000 * turn[img_idx]
        groups = torch.unique(key)
        if groups.numel() < 2:
            return None
        out = []
        for g in groups:
            m = torch.nonzero(key == g).flatten()
            k = int(img_budget * m.numel() / si.numel())
            if k > 0:
                out.append(m[torch.topk(si[m], min(k, m.numel())).indices])
        return torch.cat(out) if out else None

    def _evict_recency(self, cache_info, target):
        n = int(cache_info.length)
        if target >= n:
            return None
        if target <= 0:
            return Keep(torch.empty(0, dtype=torch.long))
        sink = min(self.kv_sink, target)
        dev = torch.device("cpu")
        for name in ("turn_id", "image_id", "age"):
            v = getattr(cache_info, name, None)
            if isinstance(v, torch.Tensor):
                dev = v.device
                break
        keep = torch.cat([torch.arange(sink, device=dev), torch.arange(n - (target - sink), n, device=dev)])
        return Keep(torch.unique(keep))

    # ------------------------------------------------------------------ turns
    def on_new_turn(self, turn_id, info, budget):
        self._clear_turn_visual()
        try:
            self._turn = int(turn_id)
        except Exception:
            self._turn = 2
        self._orig_img = 0
        return None

    def _new_conversation(self):
        self._clear_turn_visual()
        self._turn = 1
        self._layer_budget = {}
        self._orig_img = 0
