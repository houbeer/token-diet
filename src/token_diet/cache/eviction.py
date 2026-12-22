"""Layer-profiled, attention-ranked KV-cache eviction ("DivKV" / "MTKV" eviction).

After each turn's prefill the runner calls ``evict(layer, ...)`` once per LLM layer; it can call it
again during decoding if a layer exceeds ``budget.kv_cap(layer)``. Evicted entries are gone for good.

**Budget.** Each layer keeps ``mem_frac x share[layer] x (text tokens + ORIGINAL image tokens)``
entries, i.e. a share of the prompt length *before* projector pruning. Memory savings are then
measured against the full model, not against the already-pruned prompt. ``share`` is a per-layer
profile normalised to mean 1 (default: layers 0-7 = 0.25, 8-12 = 0.8, 13-17 = 1.9, 18-27 = 1.35),
chosen because an eviction lab on 8 training dialogues found decoding nearly insensitive to
eviction in layers 0-7 and most sensitive in layers 13-17 (claude/experiments/ROUND3.md).
From turn 2 the turn-1 budget is frozen and grows by ``min(cap, growth x (turn - 1))`` entries
(scaled by the layer share) plus ``mem_frac`` of any newly added image tokens.

**Ranking.** score = w_last * (attention from the latest query) + w_cum * (cumulative attention /
exposure), each normalised to sum 1. Exposure is the number of queries that could attend to a
position during prefill (``n - i``), plus its decoding age when ``use_true_age`` is on.

**Selection order.** (1) attention sinks (first ``kv_sink``) and the recent window (last
``kv_recent``) are always kept; (2) text entries (question, history, answers) are protected up to
``text_share`` of the budget; (3) image entries share the rest, split fairly across (image, turn)
groups, and within each group a ``cover_frac`` share is forced to be spread over the sequence
(one winner per block), so later questions about other regions still find some visual context.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from ..utils.tensor_ops import block_winners, parse_ids, top_k_sorted, types_list

DEFAULT_LAYER_PROFILE = [0.25] * 8 + [0.8] * 5 + [1.9] * 5 + [1.35] * 10


def normalised_profile(raw) -> list[float]:
    """Scale a per-layer profile to mean 1 (empty or invalid -> ``[]``, i.e. uniform)."""
    try:
        p = [float(x) for x in (raw or [])]
        m = sum(p) / len(p) if p else 0.0
        return [x / m for x in p] if m > 0 else []
    except Exception:
        return []


@dataclass
class EvictionConfig:
    mem_frac: float = 0.09
    kv_keep: float = 0.35
    kv_min_keep: int = 48
    kv_turn_growth: int = 36
    linear_growth: bool = True
    kv_growth_cap: int = 144
    kv_sink: int = 4
    kv_recent: int = 16
    text_share: float = 0.6
    cover_frac: float = 0.4
    w_last: float = 1.0
    w_cum: float = 0.5
    image_fair: bool = True
    fair_with_cover: bool = True
    use_true_age: bool = True
    safe_history_img: bool = True
    profile: list = field(default_factory=lambda: normalised_profile(DEFAULT_LAYER_PROFILE))

    def share(self, layer: int) -> float:
        return self.profile[layer] if 0 <= layer < len(self.profile) else 1.0


def attention_score(n: int, attn_stats, cache_info, cfg: EvictionConfig):
    """Combined importance per cached position, or ``None`` if no usable statistics."""
    if attn_stats is None:
        return None
    parts = []
    last = getattr(attn_stats, "last", None)
    cum = getattr(attn_stats, "cumulative", None)
    if isinstance(last, torch.Tensor) and last.numel() >= n:
        parts.append((cfg.w_last, last.reshape(-1, n).float().mean(0) if last.dim() > 1 else last.float()[:n]))
    if isinstance(cum, torch.Tensor) and cum.numel() >= n:
        c = cum.reshape(-1, n).float().mean(0) if cum.dim() > 1 else cum.float()[:n]
        exposure = torch.arange(n, 0, -1, device=c.device, dtype=c.dtype)
        if cfg.use_true_age and cache_info is not None:
            age = getattr(cache_info, "age", None)
            if isinstance(age, torch.Tensor) and age.numel() == n:
                exposure = exposure + age.to(device=c.device, dtype=c.dtype).clamp_min(0)
        parts.append((cfg.w_cum, c / exposure))
    if not parts:
        return None
    score = 0
    for w, s in parts:
        s = torch.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0)
        tot = s.sum()
        score = score + w * (s / tot if float(tot) > 0 else s)
    return score


def fair_shares(si, img_idx, cache_info, img_budget: int, cover_frac: float = 0.0):
    """Positions (into ``img_idx``) forced in by per-(image, turn) proportional quotas.

    Returns ``None`` when there are fewer than two groups (then the global ranking applies).
    """
    n, dev = int(cache_info.length), si.device
    ids = parse_ids(getattr(cache_info, "image_id", None), n, dev)
    if ids is None:
        return None
    key = ids[img_idx]
    if int((key >= 0).sum()) < 2:
        return None
    turn = parse_ids(getattr(cache_info, "turn_id", None), n, dev)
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
            sg[block_winners(sg, max(1, math.ceil(m.numel() / n_cov)))] = float("inf")
        out.append(m[torch.topk(sg, k, sorted=False).indices])
    return torch.cat(out) if out else None


def select_entries(n: int, target: int, score: torch.Tensor, cache_info, cfg: EvictionConfig) -> torch.Tensor:
    """Sorted positions to keep (exactly ``target`` of them when ``target < n``)."""
    dev = score.device
    big = float("inf")
    types = types_list(getattr(cache_info, "token_type", None), n)
    pos = torch.arange(n, device=dev)
    forced = (pos < min(cfg.kv_sink, target)) | (pos >= n - min(cfg.kv_recent, target))
    if types is None:  # no modality information: plain ranking with sinks / recent forced
        s = score.clone()
        s[forced] = big
        return top_k_sorted(s, target)
    n_forced = int(forced.sum())
    if n_forced > target:
        return pos[n - target:]

    is_img = torch.tensor([t == "image" for t in types], device=dev)
    if cfg.safe_history_img:
        # A runner may relabel earlier turns' entries as "history". Treat those that carry a real
        # image id as image entries, but only if text entries are recognisably marked with -1
        # (guards against a runner that fills image_id with 0 for text).
        ids_t = parse_ids(getattr(cache_info, "image_id", None), n, dev)
        if ids_t is not None and bool((ids_t < 0).any()):
            is_hist = torch.tensor([t == "history" for t in types], device=dev)
            is_img = is_img | (is_hist & (ids_t >= 0))

    # 1) text (question / history / answers), protected up to text_share of the budget
    text_cand = ~is_img & ~forced
    n_text = min(int(text_cand.sum()), max(0, int(cfg.text_share * target) - n_forced), target - n_forced)
    keep_text = top_k_sorted(score.masked_fill(~text_cand, -big), n_text) if n_text > 0 else pos[:0]

    # 2) image entries: fair per-image quotas with intra-image spread, else global + spread
    img_budget = target - n_forced - keep_text.numel()
    img_idx = torch.nonzero(is_img & ~forced).flatten()
    if img_budget > 0 and img_idx.numel() > img_budget:
        si = score[img_idx].clone()
        fair = None
        if cfg.image_fair:
            try:
                fair = fair_shares(si, img_idx, cache_info, img_budget, cfg.cover_frac if cfg.fair_with_cover else 0.0)
            except Exception:
                fair = None
        if fair is not None:
            si[fair] = big
        n_cover = int(cfg.cover_frac * img_budget) if fair is None else 0
        if n_cover > 0:
            si[block_winners(si, max(1, math.ceil(img_idx.numel() / n_cover)))] = big
        keep_img = img_idx[top_k_sorted(si, img_budget)]
    elif img_budget > 0:
        keep_img = img_idx
    else:
        keep_img = pos[:0]

    # 3) any budget left over (e.g. fewer image entries than budget) goes to the best of the rest
    keep = torch.cat([torch.nonzero(forced).flatten(), keep_text, keep_img])
    left = target - keep.numel()
    if left > 0:
        rest = torch.ones(n, dtype=torch.bool, device=dev)
        rest[keep] = False
        keep = torch.cat([keep, top_k_sorted(score.masked_fill(~rest, -big), min(left, int(rest.sum())))])
    return torch.sort(keep).values


def recency_keep(cache_info, target: int, sink: int):
    """Fallback without attention statistics: sinks plus the most recent entries."""
    n = int(cache_info.length)
    if target >= n:
        return None
    sink = min(sink, target)
    dev = torch.device("cpu")
    for name in ("turn_id", "image_id", "age"):
        v = getattr(cache_info, name, None)
        if isinstance(v, torch.Tensor):
            dev = v.device
            break
    keep = torch.cat([torch.arange(sink, device=dev), torch.arange(n - (target - sink), n, device=dev)])
    return torch.unique(keep)
