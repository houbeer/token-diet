"""HAICK 2026 Token Diet — Team Transformers (Round 7).

Safe-contract progressive visual compression + anti-forgetting multi-turn DivKV eviction.

Hard Architectural Invariants (learned from Round 4–6 forensic audit):
1. STRICT #63 r3a HOOK CONTRACT ONLY:
   - `projector`: ALWAYS prunes directly (NEVER defers projector pruning to llm_layer_0 or llm_layer_1).
   - `llm`: AT MOST ONE `llm_layer_K` cut per prefill, strictly at K >= 2. ZERO llm_layer_0 / llm_layer_1 cuts,
     ZERO two-stage LLM cuts, ZERO gapped-position tracking risks.
   - `evict`: Safe modality detection (never blindly treats image_id >= 0 as image unless negative sentinel
     values exist for non-image tokens).
2. SINGLE-IMAGE TASK COVERAGE (DocVQA, ChartQA, CountBench, Scene OCR, Spatial, GQA, MCQ):
   - M1 Small-tile protection: 1-tile (256-tok) and 2–3 tile images account for <4% of total LLM FLOPs
     yet hold ~38% of CountBench and many small-object/diagram tasks; smooth token-count retention floor
     preserves them at near-zero compute cost.
   - M2 Edge/foreground-aware projector scoring (optional `proj_mode="edge_v1"`): 4-neighbor spatial
     edge novelty + local 4x4 cell contrast with reduced global-distinctiveness penalty (so identical
     countable objects like eggs/icons are NOT penalized) and `cell_reserve=1` (eliminating blank-margin
     waste on documents/charts while preserving 16x16 spatial coverage).
   - M3 Post-horizon single LLM cut (`llm_layer` 10–14 instead of 3, or continuous projector complexity
     adaptation still using strictly 1 projector cut + 1 LLM cut): lets visual perception (OCR, charts,
     counting) finish in lower/middle layers before cutting visual tokens in deeper layers.
3. ANTI-FORGETTING MULTI-TURN EVICTION (M4):
   - Turn-scaling KV budget (`linear_growth`) calibrated so Turn 1 stays tight (~89.6–90% memory saved)
     while Turns 3–5 receive linear growth instead of r3a's flat frozen cap.
   - True-age exposure normalization (`use_true_age=True`): prevents old Turn-1 cumulative attention from
     drowning out newly added Turn-2..5 tokens.
   - Per-image fair quotas WITH intra-image spatial block coverage (`fair_with_cover=True`): fixes r4c's
     bug where `image_fair=True` disabled `cover_frac`, preserving unqueried regions of every image for
     future turns.
   - Optional spatial coverage blend at `llm_layer_K` (`llm_block=8` or `llm_vis_w > 0`) so Turn-1
     question-conditioned pruning retains page-wide visual context for later turns.

With all Round 7 switches at their defaults, this code reproduces #63 r3a indices bit-for-bit.
"""
import math

import torch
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


class Solution:
    # ------------------------------------------------------------------ setup
    def setup(self, model, processor, config, weights_dir):
        c = config or {}
        # Base r3a visual parameters
        self.p_keep = _cfg(c, "projector_keep", 0.40)
        self.p_small_bonus = _cfg(c, "small_bonus", 0.08)
        self.p_norm_w = _cfg(c, "norm_weight", 0.15)
        self.llm_layer = max(2, _cfg(c, "llm_layer", 3, int))
        self.llm_keep = _cfg(c, "llm_keep", 1.0)
        self.llm_block = _cfg(c, "llm_block", 16, int)
        self.llm_queries = _cfg(c, "llm_queries", 8, int)
        self.comp_target = _cfg(c, "comp_target", 0.0)
        self.llm_keep_max = _cfg(c, "llm_keep_max", 0.80)

        # M1: Small-tile protection (0.0 = disabled, exact r3a behavior)
        self.small_tile_1 = _cfg(c, "small_tile_1", 0.0)        # projector keep floor for 1-tile (<=256 tok)
        self.small_tile_3 = _cfg(c, "small_tile_3", 0.0)        # projector keep floor for <=3 tiles (<=768 tok)
        self.small_llm_min_img = _cfg(c, "small_llm_min_img", 32, int)  # skip LLM cut if n_img < this

        # M2: Projector scoring mode ("r3a" | "edge_v1")
        self.proj_mode = str(c.get("proj_mode", "r3a"))
        self.cell_reserve = _cfg(c, "cell_reserve", 2, int)     # 2 for r3a, 1 for edge_v1

        # M3: Safe projector-only complexity adaptation (NEVER defers to L0/L1!)
        # adapt_mode: "none" (uniform single LLM cut) | "proj_adapt" (continuous budget at projector + 1 LLM cut)
        self.adapt_mode = str(c.get("adapt_mode", "none"))
        self.rich_lo = _cfg(c, "rich_lo", 10.8)
        self.rich_hi = _cfg(c, "rich_hi", 12.6)
        self.rich_p_keep = _cfg(c, "rich_p_keep", 0.56)         # projector keep at level=1 (dense/doc/chart)
        self.rich_llm_layer = max(2, _cfg(c, "rich_llm_layer", 13, int))
        self.rich_llm_keep = _cfg(c, "rich_llm_keep", 0.24)     # LLM keep at rich_llm_layer
        self.photo_p_keep = _cfg(c, "photo_p_keep", 0.40)       # projector keep at level=0 (photo)
        self.photo_llm_layer = max(2, _cfg(c, "photo_llm_layer", 8, int))
        self.photo_llm_keep = _cfg(c, "photo_llm_keep", 0.36)
        self.multi_p_keep = _cfg(c, "multi_p_keep", 0.38)       # 2nd+ image / multi-image projector keep
        self.multi_llm_layer = max(2, _cfg(c, "multi_llm_layer", 3, int))
        self.multi_llm_keep = _cfg(c, "multi_llm_keep", 0.45)

        # Optional multi-turn visual coverage blend at llm_layer_K (0.0 = pure question attention like r3a)
        self.llm_vis_w = _cfg(c, "llm_vis_w", 0.0)

        # M4: KV cache eviction (r3a defaults + anti-forgetting switches)
        self.mem_frac = _cfg(c, "mem_frac", 0.095)
        self.kv_keep = _cfg(c, "kv_keep", 0.35)
        self.kv_min_keep = _cfg(c, "kv_min_keep", 48, int)
        self.kv_turn_growth = _cfg(c, "kv_turn_growth", 64, int)
        self.linear_growth = bool(_cfg(c, "linear_growth", False, bool))
        self.kv_growth_cap = _cfg(c, "kv_growth_cap", 144, int)
        self.kv_sink = _cfg(c, "kv_sink", 4, int)
        self.kv_recent = _cfg(c, "kv_recent", 16, int)
        self.text_share = _cfg(c, "text_share", 0.60)
        self.cover_frac = _cfg(c, "cover_frac", 0.30)
        self.w_last = _cfg(c, "w_last", 1.0)
        self.w_cum = _cfg(c, "w_cum", 0.5)
        self.evict_mode = str(c.get("evict_mode", "v2"))
        self.image_fair = bool(_cfg(c, "image_fair", False, bool))
        self.fair_with_cover = bool(_cfg(c, "fair_with_cover", False, bool))
        self.use_true_age = bool(_cfg(c, "use_true_age", False, bool))
        self.safe_history_img = bool(_cfg(c, "safe_history_img", False, bool))
        try:
            p = [float(x) for x in (c.get("layer_profile") or [])]
            m = sum(p) / len(p) if p else 0.0
            self.profile = [x / m for x in p] if m > 0 else []
        except Exception:
            self.profile = []
        self.mem_late = _cfg(c, "mem_late", 0.0)

        # Per-conversation state (ZERO discarded features ever retained!)
        self._conv_tokens = 0
        self._turn = 1
        self._layer_budget = {}
        self._orig_img = 0
        self._evicted = True
        self._clear_turn_visual()

        # Read-only references to frozen LM modules
        self._lm = None
        try:
            if self.llm_keep < 1.0 or self.adapt_mode != "none":
                self._lm = self._find_lm(model)
                from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
                self._rope = apply_rotary_pos_emb
        except Exception:
            self._lm = None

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
        self._img_levels = []     # list of scalar level per image in this turn
        self._llm_cut_done = False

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
        # HARD INVARIANT: NEVER cut at layer 0 or layer 1, and NEVER cut more than ONCE per prefill!
        if li < 2 or self._llm_cut_done:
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
        t = _as_int(getattr(info, "turn_id", None), 1)
        if t <= 1 and self._evicted:
            self._new_conversation()
        if self._evicted:
            self._clear_turn_visual()
        self._evicted = False
        n = int(tokens.shape[0])
        self._orig_img += n
        is_first_img = (len(self._img_levels) == 0) and (t <= 1)

        if self.adapt_mode == "proj_adapt":
            level = self._rich_level(tokens) if (is_first_img and n >= 256 and n % 256 == 0) else 0.0
            if not is_first_img:
                base_frac = self.multi_p_keep
            else:
                base_frac = self.photo_p_keep + level * (self.rich_p_keep - self.photo_p_keep)
            self._img_levels.append(level)
            return self._select_projector(tokens, base_frac)

        self._img_levels.append(0.0)
        return self._select_projector(tokens, self.p_keep)

    def _effective_proj_frac(self, n, base_frac):
        frac = base_frac + self.p_small_bonus * max(0.0, 1.0 - n / 1024.0)
        if self.small_tile_1 > 0.0 and n <= 256:
            frac = max(frac, self.small_tile_1)
        elif self.small_tile_3 > 0.0 and n <= 768:
            frac = max(frac, self.small_tile_3)
        return min(1.0, frac)

    def _select_projector(self, tokens, base_frac):
        n, d = tokens.shape
        if base_frac >= 1.0 or n <= 1:
            return None
        frac = self._effective_proj_frac(n, base_frac)
        k = max(1, int(n * frac))
        if k >= n:
            return None

        x = tokens.float()
        size = x.norm(dim=-1)
        u = F.normalize(x, dim=-1)

        if n % 256:
            s = _z(1.0 - u @ F.normalize(u.mean(0), dim=0)) + self.p_norm_w * _z(size)
            s = s.clone()
            s[_block_winners(s, 16)] = float("inf")
            return Keep(_top_sorted(s, max(k, (n + 15) // 16)))

        grid = torch.arange(n, device=tokens.device).view(-1, 4, 4, 4, 4).transpose(2, 3).reshape(-1, 16)
        cu = u[grid]  # [cells, 16, d]
        contrast = 1.0 - (cu * F.normalize(cu.mean(1, keepdim=True), dim=-1)).sum(-1)
        distinct = 1.0 - (cu * F.normalize(u.mean(0), dim=0)).sum(-1)

        if self.proj_mode == "edge_v1":
            # 4-neighbor spatial edge novelty inside each 16x16 tile (never wraps across tiles or rows)
            ut = u.view(-1, 16, 16, d)
            h_sim = (ut[:, :, :-1] * ut[:, :, 1:]).sum(-1)
            v_sim = (ut[:, :-1, :] * ut[:, 1:, :]).sum(-1)
            lr = torch.maximum(F.pad(h_sim, (1, 0), value=-1.0), F.pad(h_sim, (0, 1), value=-1.0))
            ud = torch.maximum(F.pad(v_sim, (0, 0, 1, 0), value=-1.0), F.pad(v_sim, (0, 0, 0, 1), value=-1.0))
            edge = (1.0 - 0.5 * (lr + ud)).flatten()
            score = (
                0.45 * _z(contrast)
                + 0.35 * _z(edge[grid])
                + 0.10 * _z(distinct)
                + 0.10 * _z(size[grid])
            )
            reserve = min(max(0, self.cell_reserve), k // max(1, grid.shape[0]))
        else:
            # Exact r3a projector scoring (bit-for-bit parity!)
            score = 0.6 * _z(contrast) + 0.4 * _z(distinct) + self.p_norm_w * _z(size[grid])
            reserve = self.cell_reserve if k >= self.cell_reserve * grid.shape[0] else 1

        if reserve > 0:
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
        if self.adapt_mode == "none":
            if self.llm_keep >= 1.0 or li != self.llm_layer:
                return None
            res = self._select_llm(h, info, li, self.llm_keep, self.llm_block)
            if res is not None:
                self._llm_cut_done = True
            return res

        # proj_adapt: strictly ONE LLM cut per prefill, chosen by image count & complexity level
        single = (len(self._img_levels) == 1) and (self._turn <= 1)
        level = self._img_levels[0] if single else 0.0
        if not single:
            target_layer, target_keep = self.multi_llm_layer, self.multi_llm_keep
        elif level > 0.0:
            target_layer = self.rich_llm_layer
            target_keep = self.rich_llm_keep + (1.0 - level) * max(0.0, 0.34 - self.rich_llm_keep)
        else:
            target_layer, target_keep = self.photo_llm_layer, self.photo_llm_keep

        if li != target_layer or target_keep >= 1.0:
            return None
        res = self._select_llm(h, info, li, target_keep, self.llm_block)
        if res is not None:
            self._llm_cut_done = True
        return res

    def _select_llm(self, h, info, depth, base_keep, block):
        types = _types_list(getattr(info, "token_type", None), h.shape[0])
        if types is None or self._lm is None:
            return None
        n = h.shape[0]
        is_img = torch.tensor([t == "image" for t in types], device=h.device)
        n_img = int(is_img.sum())
        if n_img < self.small_llm_min_img:
            return None
        img_pos = [i for i, t in enumerate(types) if t == "image"]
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
        cos, sin = self._lm.rotary_emb(x[None], pos[None])
        _, k = self._rope(k[None], k[None], cos, sin)
        q, _ = self._rope(q[None], q[None], cos[:, qi], sin[:, qi])
        q, k = q[0], k[0]
        k = k.repeat_interleave(q.shape[0] // k.shape[0], 0)
        sc = torch.matmul(q.float(), k.float().transpose(1, 2)) * (hd ** -0.5)
        sc = sc.masked_fill(pos[None, None, :] > qi[None, :, None], float("-inf"))
        p = torch.softmax(sc, -1).mean((0, 1))

        keep_parts = [torch.nonzero(~is_img).flatten()]
        spans = self._find_spans(types)
        llm_keep = (
            self._budget_keep(n, n_img, depth, base_keep)
            if (len(spans) > 1 and self.comp_target > 0.0)
            else base_keep
        )
        for a, b in spans:
            s = p[a:b].clone()
            m = b - a
            if self.llm_vis_w > 0.0 and m > 1:
                # Blend question attention with visual distinctiveness of live hidden states (multi-turn safe)
                u_span = F.normalize(h[a:b].float(), dim=-1)
                v_dist = 1.0 - u_span @ F.normalize(u_span.mean(0), dim=0)
                s = (1.0 - self.llm_vis_w) * _z(s) + self.llm_vis_w * _z(v_dist)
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
            if cap is not None and math.isfinite(float(cap)) and cap > 0:
                target = min(target, int(cap))
        except Exception:
            pass
        return max(1, min(target, n))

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

        is_img = torch.tensor([t == "image" for t in types], device=dev)
        if self.safe_history_img:
            # Safe check: ONLY use image_id >= 0 for 'history' entries if negative sentinels exist!
            ids_t = _parse_ids(getattr(cache_info, "image_id", None), n, dev)
            if ids_t is not None and bool((ids_t < 0).any()):
                is_hist = torch.tensor([t == "history" for t in types], device=dev)
                is_img = is_img | (is_hist & (ids_t >= 0))

        # 1) Protect text (question / history / answers) up to text_share of target
        text_cand = ~is_img & ~forced
        n_text = min(int(text_cand.sum()), max(0, int(self.text_share * target) - n_forced), target - n_forced)
        keep_text = _top_sorted(score.masked_fill(~text_cand, -big), n_text) if n_text > 0 else pos[:0]

        # 2) Image entries: fair per-image quotas WITH intra-image spatial block coverage
        img_budget = target - n_forced - keep_text.numel()
        img_idx = torch.nonzero(is_img & ~forced).flatten()
        if img_budget > 0 and img_idx.numel() > img_budget:
            si = score[img_idx].clone()
            fair = None
            if self.image_fair:
                try:
                    fair = self._fair_shares(si, img_idx, cache_info, img_budget, self.cover_frac if self.fair_with_cover else 0.0)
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
    def _fair_shares(si, img_idx, cache_info, img_budget, cover_frac=0.0):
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
            if k <= 0:
                continue
            if k >= m.numel():
                out.append(m)
                continue
            sg = si[m].clone()
            n_cov = int(cover_frac * k)
            if n_cov > 0:
                sg[_block_winners(sg, max(1, math.ceil(m.numel() / n_cov)))] = float("inf")
            out.append(m[torch.topk(sg, k, sorted=False).indices])
        return torch.cat(out) if out else None

    def _evict_recency(self, cache_info, target):
        n = int(cache_info.length)
        if target >= n:
            return None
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
