"""Transformers. Conditional visual pruning and DivKV."""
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
            return int(max(x)) if len(x) else default
        return int(x)
    except Exception:
        return default


def _z(x):
    return ((x - x.mean()) / x.std(unbiased=False).clamp_min(1e-5)).clamp(-3, 3)


def _top_sorted(score, k):
    k = max(0, min(int(k), score.numel()))
    return torch.sort(torch.topk(score, k, sorted=False).indices).values


def _block_winners(score, block):
    """Index of the best element of each contiguous block (last block may be short)."""
    n = score.numel()
    pad = (-n) % block
    s = F.pad(score, (0, pad), value=-float("inf")).view(-1, block)
    return s.argmax(1) + block * torch.arange(s.shape[0], device=score.device)


def _types_list(tt, n):
    if isinstance(tt, (list, tuple)) and len(tt) == n and all(isinstance(t, str) for t in tt):
        return list(tt)
    return None


def _queries(types, last, tail_count, body_count):
    # Only metadata and positions. No access to the question string or token IDs.
    prompt = [i for i in range(last + 1, len(types)) if types[i] == 'prompt']
    tail = prompt[-tail_count:]
    # Avoid the image closing delimiter and the trailing chat wrapper. Leave a
    # gap before the tail if there is enough context for a separate body.
    body = prompt[2:-(tail_count + 5)] or prompt[:-tail_count]
    if len(body) > body_count:
        # Keep the onset of the question plus a stratified sample across choices.
        first = body_count // 2
        body = body[:first] + [body[first + (2*i+1)*(len(body)-first)//(2*(body_count-first))]
                               for i in range(body_count-first)]
    return body + tail, len(body)


def _relevance(att, count, adaptive):
    # att is [query, image position], after averaging attention probabilities
    # over heads. Normalize per image so one image cannot consume all queries.
    tail = att[count:].mean(0)
    tail = tail / tail.mean().clamp_min(1e-12)
    if not count:
        return tail
    body = att[:count]
    mass = body.sum(1, keepdim=True)
    density = body / mass.clamp_min(1e-12) * body.size(1)
    # Prefer visually grounded queries, capping leverage of attention sinks.
    weight = (mass / mass.mean().clamp_min(1e-12)).clamp(0, 3).sqrt()
    weight = weight / weight.sum().clamp_min(1e-12)
    pooled = (density * weight).sum(0)
    if adaptive:
        # Allow a single specific query to retrieve a small region.
        peak = (density * weight).amax(0)
        pooled = 0.65 * pooled + 0.35 * peak / peak.mean().clamp_min(1e-12)
    return 0.45 * tail + 0.55 * pooled


def _standard(x):
    return ((x-x.mean())/x.std(unbiased=False).clamp_min(1e-5)).clamp(-3,3)

def _spatial(tokens):
    x=tokens.float()
    norm=x.norm(dim=-1)
    u=(x/norm[:,None].clamp_min(1e-8)).reshape(-1,16,16,x.shape[1])
    h=(u[:,:,:-1]*u[:,:,1:]).sum(-1)
    v=(u[:,:-1]*u[:,1:]).sum(-1)
    return norm,u,h,v

def _fields(tokens):
    norm,u,h,v=_spatial(tokens)
    # Directional nearest neighbors. Boundary patches never wrap between tiles or rows.
    lr=torch.maximum(F.pad(h,(1,0),value=-1),F.pad(h,(0,1),value=-1))
    ud=torch.maximum(F.pad(v,(0,0,1,0),value=-1),F.pad(v,(0,0,0,1),value=-1))
    novelty=(1-torch.maximum(lr,ud)).flatten()
    edges=((1-lr)*(1-ud)).clamp_min(0).sqrt().flatten()
    # Contrast in the original 4x4 cells and global distinctiveness.
    grid=torch.arange(len(tokens),device=tokens.device).view(-1,4,4,4,4).transpose(2,3).reshape(-1,16)
    flat=u.flatten(0,2)
    c=flat[grid]
    contrast=1-(c*F.normalize(c.mean(1,keepdim=True),dim=-1)).sum(-1)
    distinct=1-(c*F.normalize(flat.mean(0),dim=-1)).sum(-1)
    s=.6*_standard(contrast)+.4*_standard(distinct)+.15*_standard(norm[grid])
    return grid,s,novelty,edges,norm

def _choose(grid,s,k):
    s=s.scatter(1,s.topk(2,dim=1).indices,float('inf'))
    return grid.flatten()[s.flatten().topk(k,sorted=False).indices].sort().values

def _early(tokens,k,kind):
    grid,s,novelty,edges,norm=_fields(tokens)
    if kind=='axes':
        # Blank stretches repeat in both directions. Preserve nonredundant
        # endpoints as well as edges with structure along one axis.
        s=.50*s+.30*_standard(novelty)[grid]+.20*_standard(edges)[grid]
    return _choose(grid,s,k)

class Solution:
    def setup(self, model, processor, config, weights_dir):
        c = config or {}
        self.p_keep = _cfg(c, "projector_keep", 0.40)
        self.p_small_bonus = _cfg(c, "small_bonus", 0.08)
        self.p_norm_w = _cfg(c, "norm_weight", 0.15)
        self.llm_layer = _cfg(c, "llm_layer", 3, int)
        self.llm_keep = _cfg(c, "llm_keep", 1.0)
        self.llm_block = _cfg(c, "llm_block", 16, int)
        self.llm_queries = _cfg(c, "llm_queries", 32, int)
        self.mem_frac = _cfg(c, "mem_frac", 0.095)
        self.kv_keep = _cfg(c, "kv_keep", 0.35)          # fallback when original size is unknown
        self.kv_min_keep = _cfg(c, "kv_min_keep", 48, int)
        self.kv_turn_growth = _cfg(c, "kv_turn_growth", 64, int)
        self.kv_sink = _cfg(c, "kv_sink", 4, int)
        self.kv_recent = _cfg(c, "kv_recent", 16, int)
        self.text_share = _cfg(c, "text_share", 0.6)      # max share of the budget for text
        self.cover_frac = _cfg(c, "cover_frac", 0.3)      # image budget reserved for coverage
        self.w_last = _cfg(c, "w_last", 1.0)
        self.w_cum = _cfg(c, "w_cum", 0.5)
        self.evict_mode = c.get("evict_mode", "v2")
        # v3: per-layer share of the budget (list, normalised to mean 1), later-turn budget
        try:
            p = [float(x) for x in (c.get("layer_profile") or [])]
            m = sum(p) / len(p) if p else 0.0
            self.profile = [x / m for x in p] if m > 0 else []
        except Exception:
            self.profile = []
        self.mem_late = _cfg(c, "mem_late", 0.0)          # >0: turns >= 2 use mem_late x all original tokens
        # r4
        self.image_fair = bool(_cfg(c, "image_fair", False, bool))   # several images: split the image budget between them
        self.comp_target = _cfg(c, "comp_target", 0.0)    # several images: LLM prefill cost to aim for (0 = off)
        self.llm_keep_max = _cfg(c, "llm_keep_max", 0.8)
        self.body_queries = _cfg(c, "body_queries", 0, int)   # >0: one image span also uses earlier question tokens
        self._conv_tokens = 0
        self._turn = 1
        self._layer_budget = {}
        self._orig_img = 0
        self._evicted = True
        self._schedule_setup(c)
        self._lm = None
        try:                                              # read-only references to frozen modules
            if self.llm_keep < 1.0:
                self._lm = self._find_lm(model)
                from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
                self._rope = apply_rotary_pos_emb
        except Exception:
            self._lm = None

    @staticmethod
    def _find_lm(model):
        cands = []
        for path in ("model.language_model", "language_model.model", "language_model", "model.model", "model"):
            obj = model
            try:
                for p in path.split("."):
                    obj = getattr(obj, p)
            except AttributeError:
                continue
            cands.append(obj)
        for obj in cands:
            if hasattr(obj, "layers") and hasattr(obj, "rotary_emb"):
                return obj
        return None

    def _clear_visual(self):
        self._images=[]
        self._positions=None
        self._route='none'
        self._plan={}
        self._first_image=0

    def _schedule_setup(self,c):
        self._clear_visual()
        self.gate=1e-10
        self.overview_low=float(c['overview_low'])
        self.overview_high=float(c['overview_high'])
        self.late_at_zero=float(c['late_at_zero'])
        self.early=c['initial_selection']
        self.start_frac=float(c['initial_share'])
        self.final=int(c['final_layer'])
        self.final_frac=float(c['final_survivor_share'])
        self.photo=float(c['photo_survivor_share'])
        self.horizontal=bool(c['line'])
        self.compact_probe=bool(c['compact_probe'])
        assert 0<self.final<28 and self.overview_high>self.overview_low

    def _project(self,tokens,info):
        t=_as_int(getattr(info,'turn_id',None),self._turn)
        if t<=1 and self._evicted:
            self._new_conversation()
        self._evicted=False
        n=len(tokens)
        self._orig_img+=n
        gate=0.
        if t==1 and n>=256 and n%256==0:
            norm=float(tokens[-256:].float().norm(dim=-1).mean())
            gate=max(0.,min(1.,(self.overview_high-norm)/(self.overview_high-self.overview_low)))
        # Delay only the structured branch until all image identities are known.
        choice=None if gate>=self.gate else self._select_projector(tokens)
        self._images.append((n,n if choice is None else len(choice.idx),gate))
        return choice

    def _size(self,n,fraction):
        return min(n,int(n*(fraction+self.p_small_bonus*max(0.,1.-n/1024))))

    def _begin(self,x,info):
        types=_types_list(info.token_type,len(x))
        if types is None or not self._images:return None
        img=[i for i,t in enumerate(types) if t=='image']
        if not img:return None
        dev=x.device
        if sum(m for _,m,_ in self._images)!=len(img):
            raise ValueError('Image lengths disagree')
        single=len(self._images)==1 and img[-1]-img[0]+1==len(img)
        self._first_image=img[0]
        self._route='multi' if not single else 'photo'
        self._plan={self.llm_layer:None}
        if single and self._images[0][2]<self.gate:
            self._plan={self.llm_layer:math.ceil(len(img)*self.photo)}
            return None
        if not any(g>=self.gate for _,_,g in self._images):return None
        if single:
            self._route='document'
            level=self._images[0][2]
            rate=self.p_keep+level*(self.start_frac-self.p_keep)
            first=self._size(len(img),rate)
            late=self.late_at_zero+level*(self.final_frac-self.late_at_zero)
            self._plan={self.final:math.ceil(first*late)}
            if first==len(img):return None
            a=img[0]
            keep=_early(x[a:a+len(img)],first,self.early)
            pos=torch.arange(len(x),device=dev)
            idx=torch.cat((pos[:a],a+keep,pos[a+len(img):]))
        else:
            # Recover ordinary per-image counts for layout-like images in a
            # multiple-image prompt. Already projected spans stay untouched.
            live=torch.ones(len(x),device=dev,dtype=torch.bool)
            start=0
            for n,m,gate in self._images:
                if gate>=self.gate:
                    loc=torch.tensor(img[start:start+m],device=dev)
                    take=self._select_projector(x[loc])
                    if take is not None:
                        live[loc]=False
                        live[loc[take.idx]]=True
                start+=m
            idx=live.nonzero().flatten()
        self._positions=idx.clone()
        return Keep(idx)

    def _rank(self,score,k):
        # Apply the r4c guarantees, then spend a portion of the fixed count on
        # same-row neighbors of high-relevance surviving tokens.
        protected=score.clone()
        protected[_block_winners(score,self.llm_block)]=torch.inf
        if not self.horizontal or self._route!='document':
            return _top_sorted(protected,k)
        base=max(math.ceil(len(score)/self.llm_block),round(k/1.18))
        idx=_top_sorted(protected,base)
        if k<=base:return idx
        a=self._first_image
        live=self._positions[a:a+len(score)]-a if self._positions is not None else torch.arange(len(score),device=score.device)
        diff=live[1:]-live[:-1]
        near=((live[1:]//16==live[:-1]//16)&(diff<=2))/diff.float().clamp_min(1)
        raw=score/score.mean().clamp_min(1e-8)
        chosen=torch.zeros_like(raw)
        chosen[idx]=raw[idx].clamp(max=4)
        l=F.pad(chosen[:-1]*near,(1,0))
        r=F.pad(chosen[1:]*near,(0,1))
        rank=raw+.35*torch.maximum(l,r)+.65*torch.minimum(l,r)
        rank[idx]=torch.inf
        return _top_sorted(rank,k)

    @torch.no_grad()
    def select(self,stage,tokens,info,budget):
        if stage=='projector':return self._project(tokens,info)
        if not stage.startswith('llm_layer_'):return None
        i=int(stage.rsplit('_',1)[1])
        if i==0:return self._begin(tokens,info)
        if i not in self._plan:return None
        result=self._select_llm(tokens,info,i,self._plan[i])
        del self._plan[i]
        if not self._plan:
            self._positions=None
            self._images.clear()
        elif result is not None:
            self._positions=result.idx.clone() if self._positions is None else self._positions[result.idx]
        return result

    def _select_projector(self, tokens):
        n, _ = tokens.shape
        if self.p_keep >= 1.0 or n <= 1:
            return None
        frac = min(1.0, self.p_keep + self.p_small_bonus * max(0.0, 1.0 - n / 1024))
        k = max(1, int(n * frac))
        if k >= n:
            return None
        x = tokens.float()
        size = x.norm(dim=-1)
        u = F.normalize(x, dim=-1)
        if n % 256:
            s = _z(1 - u @ F.normalize(u.mean(0), dim=0)) + self.p_norm_w * _z(size)
            s = s.clone()
            s[_block_winners(s, 16)] = float("inf")
            return Keep(_top_sorted(s, max(k, (n + 15) // 16)))
        # tiles of 16x16 tokens in raster order -> cells of 4x4 tokens
        grid = torch.arange(n, device=tokens.device).view(-1, 4, 4, 4, 4).transpose(2, 3).reshape(-1, 16)
        cu = u[grid]                                                  # [cells, 16, d]
        contrast = 1 - (cu * F.normalize(cu.mean(1, keepdim=True), dim=-1)).sum(-1)
        distinct = 1 - (cu * F.normalize(u.mean(0), dim=0)).sum(-1)
        score = 0.6 * _z(contrast) + 0.4 * _z(distinct) + self.p_norm_w * _z(size[grid])
        reserve = 2 if k >= 2 * grid.shape[0] else 1
        top = torch.topk(score, reserve, dim=1).indices
        score = score.scatter(1, top, float("inf"))
        chosen = _top_sorted(score.flatten(), max(k, grid.shape[0] * reserve))
        return Keep(torch.sort(grid.flatten()[chosen]).values)

    def _select_llm(self, h, info, depth, count):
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
        one_span = self.body_queries > 0 and last_img - img_pos[0] + 1 == len(img_pos)
        q_idx, body = _queries(types, last_img, self.llm_queries, self.body_queries) if one_span else (
            [i for i in range(last_img + 1, n) if types[i] != "image"][-self.llm_queries:], 0)
        if not q_idx:
            q_idx = [n - 1]
        layer = self._lm.layers[depth]
        attn = layer.self_attn
        hd = attn.head_dim
        x = layer.input_layernorm(h)
        qi = torch.tensor(q_idx, device=h.device)
        q = attn.q_norm(attn.q_proj(x[qi]).view(len(q_idx), -1, hd)).transpose(0, 1)       # [H, m, d]
        k = attn.k_norm(attn.k_proj(x).view(n, -1, hd)).transpose(0, 1)                    # [Hkv, n, d]
        pos = torch.arange(n, device=h.device)
        rotary_pos = pos if self._positions is None or self.compact_probe else self._positions
        cos, sin = self._lm.rotary_emb(x[None], rotary_pos[None])
        _, k = self._rope(k[None], k[None], cos, sin)
        q, _ = self._rope(q[None], q[None], cos[:, qi], sin[:, qi])
        q, k = q[0], k[0]
        rep = q.shape[0] // k.shape[0]
        k = k.repeat_interleave(rep, 0)
        sc = torch.matmul(q.float(), k.float().transpose(1, 2)) * (hd ** -0.5)               # [H, m, n]
        sc = sc.masked_fill(pos[None, None, :] > qi[None, :, None], float("-inf"))
        if one_span:                                       # span40
            a, b = img_pos[0], last_img + 1
            score = _relevance(sc.softmax(-1).mean(0)[:, a:b], body, False)
            m = b - a
            k = max(math.ceil(m / self.llm_block), count if count is not None else math.ceil(m * self.llm_keep))
            return Keep(torch.cat([pos[:a], a + self._rank(score, min(m,k)), pos[b:]]))
        p = torch.softmax(sc, -1).mean((0, 1))                                               # [n]
        # per-image quota (image spans split by non-image tokens)
        keep_parts = [torch.nonzero(~is_img).flatten()]
        spans, start = [], None
        for i, t in enumerate(types + ["<end>"]):
            if t == "image" and start is None:
                start = i
            elif t != "image" and start is not None:
                spans.append((start, i)); start = None
        llm_keep = self._budget_keep(n, n_img) if len(spans) > 1 and self.comp_target > 0 else self.llm_keep
        for a, b in spans:
            s = p[a:b].clone()
            m = b - a
            kk = max((m + self.llm_block - 1) // self.llm_block, int(math.ceil(m * llm_keep)))
            if kk >= m:
                keep_parts.append(torch.arange(a, b, device=h.device)); continue
            s[_block_winners(s, self.llm_block)] = float("inf")
            keep_parts.append(a + _top_sorted(s, kk))
        return Keep(torch.sort(torch.cat(keep_parts)).values)

    def _budget_keep(self, n, n_img):
        """Share of image tokens to keep so that this prompt's LLM prefill costs comp_target of the
        unpruned prompt's. Attention is quadratic, so long multi-image prompts are over-compressed by a
        fixed share; never below llm_keep, never above llm_keep_max."""
        layer, L = self._lm.layers[self.llm_layer], len(self._lm.layers)
        lin = 2.0 * sum(p.numel() for p in layer.parameters() if p.dim() == 2)
        quad = 4.0 * layer.self_attn.q_proj.weight.shape[0]
        text = n - n_img
        full = text + max(self._orig_img, n_img)
        cost = lambda x: lin * x + quad * x * x            # noqa: E731
        left = (self.comp_target * L * cost(full) - self.llm_layer * cost(n)) / (L - self.llm_layer)
        if left <= 0:
            return self.llm_keep
        m = (-lin + math.sqrt(lin * lin + 4 * quad * left)) / (2 * quad) - text
        return min(self.llm_keep_max, max(self.llm_keep, m / n_img))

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
            # _orig_img counts only this turn's images (reset in on_new_turn)
            if self.mem_late > 0 and self._conv_tokens > 0:
                target = max(self.kv_min_keep, int(round(self.mem_late * self._share(layer) * self._conv_tokens)))
            else:
                target = self._layer_budget[layer]
            target += int(round(self.kv_turn_growth * self._share(layer))) + int(round(self.mem_frac * self._orig_img))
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

    def _attn_score(self, n, attn_stats):
        if attn_stats is None:
            return None
        parts = []
        last = getattr(attn_stats, "last", None)
        cum = getattr(attn_stats, "cumulative", None)
        if isinstance(last, torch.Tensor) and last.numel() >= n:
            parts.append((self.w_last, last.reshape(-1, n).float().mean(0) if last.dim() > 1 else last.float()[:n]))
        if isinstance(cum, torch.Tensor) and cum.numel() >= n:
            c = cum.reshape(-1, n).float().mean(0) if cum.dim() > 1 else cum.float()[:n]
            parts.append((self.w_cum, c / torch.arange(n, 0, -1, device=c.device, dtype=c.dtype)))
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
        score = self._attn_score(n, attn_stats)
        if score is None:
            return self._evict_recency(cache_info, target)
        dev = score.device
        big = float("inf")
        types = _types_list(getattr(cache_info, "token_type", None), n)
        pos = torch.arange(n, device=dev)
        forced = (pos < min(self.kv_sink, target)) | (pos >= n - min(self.kv_recent, target))
        if self.evict_mode != "v2" or types is None:
            s = score.clone(); s[forced] = big
            return Keep(_top_sorted(s, target))
        is_img = torch.tensor([t == "image" for t in types], device=dev)
        # 0) forced: attention sinks + recent window (any type)
        n_forced = int(forced.sum())
        if n_forced > target:
            return Keep(pos[n - target:])
        # 1) text (question / history / answers): protected up to text_share of the budget
        text_cand = ~is_img & ~forced
        n_text = min(int(text_cand.sum()), max(0, int(self.text_share * target) - n_forced), target - n_forced)
        keep_text = _top_sorted(score.masked_fill(~text_cand, -big), n_text) if n_text > 0 else pos[:0]
        # 2) images: attention ranking with a share reserved for spread-out coverage
        img_budget = target - n_forced - keep_text.numel()
        img_idx = torch.nonzero(is_img & ~forced).flatten()
        if img_budget > 0 and img_idx.numel() > img_budget:
            si = score[img_idx].clone()
            fair = self._fair_shares(si, img_idx, cache_info, img_budget) if self.image_fair else None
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
        if left > 0:                                       # unused budget (e.g. few images): best of the rest
            rest = torch.ones(n, dtype=torch.bool, device=dev); rest[keep] = False
            keep = torch.cat([keep, _top_sorted(score.masked_fill(~rest, -big), min(left, int(rest.sum())))])
        return Keep(torch.sort(keep).values)

    @staticmethod
    def _fair_shares(si, img_idx, cache_info, img_budget):
        """Each live image's best entries, with a budget in proportion to its live size. None when there is
        one image or the images cannot be told apart."""
        n, dev = int(cache_info.length), si.device
        ids = getattr(cache_info, "image_id", None)
        ids = None if ids is None else torch.as_tensor(ids, device=dev).reshape(-1).long()
        if ids is None or ids.numel() != n:
            return None
        key = ids[img_idx]
        turn = getattr(cache_info, "turn_id", None)
        if isinstance(turn, torch.Tensor) and turn.numel() == n:
            key = key + 1000 * turn.to(dev)[img_idx].long()      # ids may restart in each turn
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
        self._clear_visual()
        try:
            self._turn = int(turn_id)
        except Exception:
            self._turn = 2
        self._orig_img = 0
        return None

    def _new_conversation(self):
        self._clear_visual()
        self._turn = 1
        self._layer_budget = {}
        self._orig_img = 0
