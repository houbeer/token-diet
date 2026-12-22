"""Transformers | spatially balanced visual compression for InternVL3.5."""
import torch


def _z(x):
    return ((x - x.mean()) / x.std(unbiased=False).clamp_min(1e-5)).clamp(-3, 3)


def _best(scores, count):
    # Stable tie breaking, then restore causal order.
    return scores.argsort(descending=True, stable=True)[:count].sort().values


def _unit(x):
    return torch.nn.functional.normalize(x, dim=-1, eps=1e-6)


def _cover(score, width):
    """Promote the strongest member of each contiguous block."""
    blocks = torch.nn.functional.pad(score, (0, -len(score) % width), value=-torch.inf).view(-1, width)
    winners = blocks.argmax(1) + width * torch.arange(len(blocks), device=score.device)
    return score.scatter(0, winners, torch.inf)


class Solution:
    def setup(self, model, processor, config, weights_dir):
        cfg = config or {}
        self.fraction = float(cfg.get('projector_keep', 0.4))
        self.bonus = float(cfg.get('small_bonus', 0.08))
        self.norm = float(cfg.get('norm_weight', 0.15))
        self.merge = bool(cfg.get('merge', False))
        self.layer = int(cfg.get('llm_layer', 4))
        self.late = float(cfg.get('llm_keep', 0.65))
        self.query = float(cfg.get('query_weight', 0.35))
        self.kv = float(cfg.get('kv_keep', 1.0))

    def project(self, tokens):
        """Return sorted anchor positions and optional merged data and assignments."""
        n, d = tokens.shape
        frac = self.fraction + self.bonus * max(0., 1. - n / 1024)
        k = max(1, int(n * frac))
        if k >= n:
            return None
        x = tokens.float()
        size = x.norm(dim=-1)
        if n % 256:
            # Unknown layout. Use sequence-local neighborhoods, never reshape as tiles.
            u = _unit(x)
            s = _z(1 - (u * u.mean(0)).sum(-1)) + self.norm * _z(size)
            return _best(_cover(s, 16), max(k, (n+15)//16)), None, None

        # 16 by 16 per tile after pixel shuffle. Each cell holds 4 by 4.
        device = tokens.device
        grid = torch.arange(n, device=device).view(-1, 4, 4, 4, 4).transpose(2, 3).reshape(-1, 16)
        cells = x[grid]
        u = _unit(cells)
        contrast = 1 - (u * u.mean(1, keepdim=True)).sum(-1)
        distinct = 1 - (u * u.mean((0, 1))).sum(-1)
        score = 0.60 * _z(contrast) + 0.40 * _z(distinct) + self.norm * _z(size[grid])
        # Reserve one or two per cell. Let detailed regions compete for the rest.
        reserve = 2 if k >= n // 4 else 1
        top = score.argsort(dim=1, descending=True, stable=True)[:, :reserve]
        ranked = score.scatter(1, top, torch.inf).flatten()
        chosen = _best(ranked, max(k, len(grid) * reserve))
        anchors = grid.flatten()[chosen].sort().values
        if not self.merge:
            return anchors, None, None

        # Local matching only, at most 16 possible destinations per token.
        slots = torch.arange(16, device=device)
        selected = torch.zeros(n, dtype=torch.bool, device=device).scatter_(0, anchors, True)[grid]
        sim = torch.bmm(u, u.transpose(1, 2))
        nearest = sim.masked_fill(~selected[:, None, :], -torch.inf).argmax(-1)
        owner = torch.where(selected, slots, nearest)
        member = (owner[:, None, :] == slots[:, None]).float()
        means = torch.bmm(member, cells) / member.sum(-1, keepdim=True).clamp_min(1)
        # Blend with the anchor to reduce blurring of high-contrast details.
        restored = torch.empty_like(x)
        restored[grid] = 0.6 * cells + 0.4 * means
        mapping = torch.empty(n, device=device, dtype=torch.long)
        mapping[grid] = grid.gather(1, owner)
        return anchors, restored[anchors].to(tokens.dtype), mapping

    def prune(self, tokens, types):
        if self.late >= 1 or types is None or len(types) != len(tokens):
            return None
        # The template exposes string token types. Use transitions to split images
        # at their text delimiters, without reading GPU indices on the host.
        spans = []
        start = None
        for i, kind in enumerate(types):
            if kind == 'image':
                if start is None:
                    start = i
            elif start is not None:
                spans.append((start, i))
                start = None
        if start is not None:
            spans.append((start, len(types)))
        if not spans:
            return None
        device = tokens.device
        prompt = [i for i,t in enumerate(types) if t == 'prompt']
        q = None
        if prompt and self.query:
            q = _unit(tokens[prompt].float()).mean(0)
        idx = torch.arange(len(tokens), device=device)
        chunks, prev = [], 0
        for a, b in spans:
            x = tokens[a:b].float()
            u = _unit(x)
            novel = _z(1 - (u * u.mean(0)).sum(-1))
            s = 0.55 * novel + 0.45 * _z(x.norm(dim=-1))
            if q is not None:
                s = s + self.query * _z((u * q).sum(-1))
            keep = max((len(x)+7)//8, int(self.late * len(x)))
            chunks.extend([idx[prev:a], a + _best(_cover(s, 8), keep)])
            prev = b
        return torch.cat(chunks + [idx[prev:]])

    @torch.no_grad()
    def select(self, stage, tokens, info, budget):
        from haick import Keep, Merge
        if stage == 'projector':
            result = self.project(tokens)
            if result is not None:
                idx, merged, owners = result
                if merged is None:
                    return Keep(idx)
                groups = {}
                for i, owner in enumerate(owners.tolist()):
                    groups.setdefault(owner, []).append(i)
                return Merge(merged, [groups[j] for j in sorted(groups)])
        elif stage == f'llm_layer_{self.layer}':
            idx = self.prune(tokens, getattr(info, 'token_type', None))
            if idx is not None:
                return Keep(idx)
        return None

    def on_new_turn(self, turn_id, info, budget):
        return None
