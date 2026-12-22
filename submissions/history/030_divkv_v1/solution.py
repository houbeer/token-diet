"""HAICK 2026 Token Diet - team Transformers (Claude track).

Method "DivKV": content-aware visual token selection + attention-guided KV-cache eviction.

1. projector stage  - per image, keep `projector_keep` of the visual tokens chosen by greedy
                      max-min diversity (farthest-point sampling on cosine distance of the projected
                      tokens), so every distinct region / text patch keeps a representative.
2. kv_cache stage   - after each turn's prefill (and during decoding if the harness cap is hit),
                      keep per layer: attention sinks (first tokens), a recent window (the question
                      and the generation prompt), and the heaviest hitters by a blend of the latest
                      query's attention and cumulative attention normalised by exposure.
                      After turn 1 the per-layer budget is frozen, so later turns do not compound
                      eviction (stable memory, no repeated irreversible cuts).

Every hook is defensive: unknown or missing metadata falls back to attention-only or
recency-only rules; no hook ever modifies the model.
"""
import math

import torch
from haick import Keep, Merge  # noqa: F401


def _cfg(cfg, key, default, cast=float):
    try:
        v = cfg.get(key, default)
        return default if v is None else cast(v)
    except Exception:
        return default


def _as_int(x, default=None):
    """int from an int / 0-d tensor / sequence (max) / None."""
    try:
        if x is None:
            return default
        if isinstance(x, torch.Tensor):
            return int(x.max().item()) if x.numel() else default
        if isinstance(x, (list, tuple)):
            return int(max(x)) if len(x) else default
        return int(x)
    except Exception:
        return default


class Solution:
    # ------------------------------------------------------------------ setup
    def setup(self, model, processor, config, weights_dir):
        self.cfg = config or {}
        c = self.cfg
        self.projector_keep = _cfg(c, "projector_keep", 0.25)
        self.projector_min_keep = _cfg(c, "projector_min_keep", 16, int)
        self.kv_keep = _cfg(c, "kv_keep", 0.35)
        self.kv_min_keep = _cfg(c, "kv_min_keep", 64, int)
        self.kv_turn_growth = _cfg(c, "kv_turn_growth", 64, int)
        self.kv_sink = _cfg(c, "kv_sink", 4, int)
        self.kv_recent = _cfg(c, "kv_recent", 24, int)
        self.w_last = _cfg(c, "w_last", 1.0)
        self.w_cum = _cfg(c, "w_cum", 0.5)
        self.layer_slope = _cfg(c, "layer_slope", 0.0)   # >0: more cache in early layers (pyramid)
        self.n_layers = None
        try:                                                 # read-only inspection of the config
            cfg_ = getattr(model, "config", None)
            tc = getattr(cfg_, "text_config", None) or getattr(cfg_, "llm_config", None) or cfg_
            self.n_layers = int(getattr(tc, "num_hidden_layers"))
        except Exception:
            self.n_layers = None
        self._turn = 1
        self._turn_now_cached = 1
        self._layer_budget = {}

    # ------------------------------------------------------------------ token selection
    @torch.no_grad()
    def select(self, stage, tokens, info, budget):
        if stage != "projector":
            return None                                      # only the projector stage is used
        try:
            t = _as_int(getattr(info, "turn_id", None))
            if t is not None and t <= 1 and self._turn != 1:
                self._new_conversation()
            nl = _as_int(getattr(info, "n_layers", None))
            if nl:
                self.n_layers = nl
        except Exception:
            pass
        if stage == "projector":
            try:
                return self._select_projector(tokens)
            except Exception:
                return None
        return None

    def _select_projector(self, tokens):
        n = int(tokens.shape[0])
        if self.projector_keep >= 1.0 or n <= 1:
            return None
        k = max(self.projector_min_keep, int(math.ceil(n * self.projector_keep)))
        if k >= n:
            return None
        return Keep(self._diverse_indices(tokens, k))

    @staticmethod
    def _diverse_indices(tokens, k):
        """Greedy max-min diversity (farthest-point sampling) on cosine distance.
        No host synchronisation inside the loop; O(k * n * d) FLOPs."""
        x = torch.nn.functional.normalize(tokens.float(), dim=-1)
        n = x.shape[0]
        mean = torch.nn.functional.normalize(x.mean(0), dim=0)
        first = torch.argmin(x @ mean)                       # most atypical token
        min_dist = 1.0 - x @ x[first]
        idx = torch.empty(k, dtype=torch.long, device=x.device)
        idx[0] = first
        taken = torch.zeros(n, dtype=torch.bool, device=x.device)
        taken[first] = True
        neg = torch.tensor(-2.0, device=x.device)
        for i in range(1, k):
            j = torch.argmax(torch.where(taken, neg, min_dist))
            idx[i] = j
            taken[j] = True
            min_dist = torch.minimum(min_dist, 1.0 - x @ x[j])
        return torch.sort(idx).values

    # ------------------------------------------------------------------ KV cache
    @torch.no_grad()
    def evict(self, layer, cache_info, attn_stats, budget):
        try:
            return self._evict(layer, cache_info, attn_stats, budget)
        except Exception:
            try:
                return self._evict_recency(layer, cache_info, budget)
            except Exception:
                return None

    def _turn_now(self, cache_info):
        t = _as_int(getattr(cache_info, "turn_id", None))
        if t is None:
            age = getattr(cache_info, "age", None)
            if isinstance(age, torch.Tensor) and age.numel() and int(age.max().item()) == 0:
                t = 1                                        # nothing decoded yet: first turn
        if t is None:
            t = self._turn
        if t <= 1 and self._turn != 1:
            self._new_conversation()
        return t

    def _layer_scale(self, layer):
        if not self.layer_slope or not self.n_layers or self.n_layers < 2:
            return 1.0
        f = layer / (self.n_layers - 1)                     # 0 .. 1
        return max(0.1, 1.0 + self.layer_slope * (1.0 - 2.0 * f))

    def _target(self, layer, n, budget):
        if self.kv_keep >= 1.0:
            target = n
        elif self._turn_now_cached <= 1 or layer not in self._layer_budget:
            target = max(self.kv_min_keep, int(round(self.kv_keep * n * self._layer_scale(layer))))
            self._layer_budget[layer] = target
        else:
            target = self._layer_budget[layer] + self.kv_turn_growth
        try:
            cap = budget.kv_cap(layer)
            if cap is not None and math.isfinite(float(cap)) and cap > 0:
                target = min(target, int(cap))
        except Exception:
            pass
        return max(1, min(target, n))

    def _evict(self, layer, cache_info, attn_stats, budget):
        n = int(cache_info.length)
        if n <= 0:
            return None
        self._turn_now_cached = self._turn_now(cache_info)
        target = self._target(layer, n, budget)
        if target >= n:
            return None
        score = self._scores(n, attn_stats, cache_info)
        if score is None:
            return self._evict_recency(layer, cache_info, budget, target)
        sink, recent = min(self.kv_sink, target), min(self.kv_recent, max(0, target - self.kv_sink))
        big = torch.finfo(score.dtype).max
        score = score.clone()
        if sink:
            score[:sink] = big
        if recent:
            score[n - recent:] = big
        keep = torch.topk(score, target, sorted=False).indices
        return Keep(torch.sort(keep).values)

    def _scores(self, n, attn_stats, cache_info):
        if attn_stats is None:
            return None
        last = getattr(attn_stats, "last", None)
        cum = getattr(attn_stats, "cumulative", None)
        parts = []
        if isinstance(last, torch.Tensor) and last.numel() >= n:
            l = last.reshape(-1, n).float().mean(0) if last.dim() > 1 else last.float()[:n]
            parts.append((self.w_last, l))
        if isinstance(cum, torch.Tensor) and cum.numel() >= n:
            c = cum.reshape(-1, n).float().mean(0) if cum.dim() > 1 else cum.float()[:n]
            # cumulative attention favours old positions (more queries saw them): normalise by
            # the number of later positions, a proxy for how many queries could attend to it
            expo = torch.arange(n, 0, -1, device=c.device, dtype=c.dtype)
            parts.append((self.w_cum, c / expo))
        if not parts:
            return None
        score = None
        for w, s in parts:
            s = torch.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0)
            tot = s.sum()
            s = s / tot if float(tot) > 0 else s
            score = w * s if score is None else score + w * s
        return score

    def _evict_recency(self, layer, cache_info, budget, target=None):
        n = int(cache_info.length)
        if target is None:
            self._turn_now_cached = self._turn_now(cache_info)
            target = self._target(layer, n, budget)
        if target >= n:
            return None
        sink = min(self.kv_sink, target)
        rest = target - sink
        dev = self._device_of(cache_info)
        keep = torch.cat([torch.arange(sink, device=dev), torch.arange(n - rest, n, device=dev)])
        return Keep(torch.unique(keep))

    @staticmethod
    def _device_of(cache_info):
        for name in ("turn_id", "image_id", "age"):
            v = getattr(cache_info, name, None)
            if isinstance(v, torch.Tensor):
                return v.device
        return torch.device("cpu")

    # ------------------------------------------------------------------ multi-turn
    def on_new_turn(self, turn_id, info, budget):
        try:
            self._turn = int(turn_id)
        except Exception:
            self._turn = 2
        return None

    def _new_conversation(self):
        self._turn = 1
        self._layer_budget = {}
