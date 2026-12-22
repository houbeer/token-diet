"""Small, deterministic tensor helpers shared by the selection and eviction code."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def zscore(x: torch.Tensor, clip: float = 3.0) -> torch.Tensor:
    """Standardise ``x`` (population std) and clip to ``[-clip, clip]``.

    Puts heterogeneous signals (cosine distances, norms) on a comparable scale before they are
    mixed linearly. The std is floored at 1e-5 so constant inputs give zeros, not NaNs.
    """
    return ((x - x.mean()) / x.std(unbiased=False).clamp_min(1e-5)).clamp(-clip, clip)


def top_k_sorted(score: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the ``k`` highest scores, returned in ascending index order."""
    k = max(0, min(int(k), score.numel()))
    if k == 0:
        return torch.empty(0, dtype=torch.long, device=score.device)
    return torch.sort(torch.topk(score, k, sorted=False).indices).values


def block_winners(score: torch.Tensor, block: int) -> torch.Tensor:
    """Index of the best score in every consecutive block of ``block`` positions.

    Used to guarantee spatial / sequential coverage: forcing one winner per block means no
    region of the sequence can be emptied entirely, whatever the global ranking says.
    """
    n = score.numel()
    pad = (-n) % block
    s = F.pad(score, (0, pad), value=-float("inf")).view(-1, block)
    return s.argmax(1) + block * torch.arange(s.shape[0], device=score.device)


def as_int(x, default=None):
    """Best-effort scalar from an int, a tensor (max) or a list (max); ``default`` on failure."""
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


def types_list(token_type, n: int):
    """``token_type`` as a list of ``n`` strings, or ``None`` if it has another form."""
    if isinstance(token_type, (list, tuple)) and len(token_type) == n and all(isinstance(t, str) for t in token_type):
        return list(token_type)
    return None


def parse_ids(raw, n: int, device) -> torch.Tensor | None:
    """Per-position integer ids (``image_id`` / ``turn_id``) as a LongTensor; ``None`` -> -1."""
    if raw is None:
        return None
    try:
        if isinstance(raw, torch.Tensor):
            t = raw.to(device).reshape(-1).long()
            return t if t.numel() == n else None
        if isinstance(raw, (list, tuple)) and len(raw) == n:
            return torch.tensor([-1 if v is None else int(v) for v in raw], dtype=torch.long, device=device)
    except Exception:
        return None
    return None
