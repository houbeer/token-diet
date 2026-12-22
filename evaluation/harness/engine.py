#!/usr/bin/env python3
"""HAICK 2026 Round 8 — Dual-T4 Engine (Anchored on #119 MTKV, Safe-Contract Candidate Matrix)."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import random
import re
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import yaml

IMG_TOKEN = "<IMG_CONTEXT>"
EOS_ID = 151645
TOPK = 20
ENC_FLOPS_PER_TILE = 723593035776.0
PROJ_FLOPS_PER_TILE = 2684354560.0
KV_BYTES_PER_TOK_LAYER = 2 * 8 * 128 * 2  # 4096 B; x28 = 114688 B
LETTER_RE = re.compile(r"^(?:Answer:\s*)?\(?([A-H])\)?\.?$", re.I)

R3A_PROFILE = [0.25] * 8 + [0.8] * 5 + [1.9] * 5 + [1.35] * 10

# Exact #119 MTKV config (official score 74.77)
MTKV_BASE = dict(
    projector_keep=0.40, small_bonus=0.08, norm_weight=0.15,
    llm_layer=3, llm_keep=0.45, llm_block=16, llm_queries=8,
    mem_frac=0.09, kv_keep=0.35, kv_min_keep=48, kv_turn_growth=36,
    kv_sink=4, kv_recent=16, text_share=0.6, cover_frac=0.4, w_last=1.0, w_cum=0.5,
    evict_mode="v2", layer_profile=R3A_PROFILE,
    linear_growth=True, kv_growth_cap=144, image_fair=True, fair_with_cover=True,
    use_true_age=True, safe_history_img=True,
)

# Matched-memory multi-turn KV v2 upgrade (CPU screen: +0.9 pp KL on T=5 dialogues at identical memory!)
KV_V2 = dict(text_share=0.45, w_cum=1.0, cover_frac=0.50)

# Single-image-safe M1 Small-Tile protection (fixes R7 MI compute leak; rescues 1-tile CountBench + Doc/OCR)
SMALL_TILE_SAFE = dict(small_tile_1=0.85, small_tile_3=0.58, small_llm_min_img=220, small_tile_first_only=True)

# Multi-image preservation (keeps MI on proven L3/45% + p=0.40 for 2nd+ images -> 100% MI at ~84% compute)
MI_SAFE = dict(multi_p_keep_override=0.40, multi_llm_override=True, multi_llm_layer=3, multi_llm_keep=0.45)

# Controlled Round 8 candidate matrix (ALL <=1 LLM cut, K>=2, clean cell_reserve=2, ZERO L0/L1/L4/L8, ZERO edge_v1!)
R8_CANDIDATES = {
    # 1. Pure matched-compute & matched-memory KV v2 ablation
    "R8_1_KVv2": {**MTKV_BASE, **KV_V2},

    # 2. Pure single-image-safe Small-Tile ablation (~80.8% compute, 0.0 pp MI leak)
    "R8_2_SmallTileSafe": {**MTKV_BASE, **SMALL_TILE_SAFE},

    # 3. Matched-compute L3 visual selection upgrade (counting-safe proj + vnorm + 1D line + block=12)
    "R8_3_L3_SelectUp": {
        **MTKV_BASE, **KV_V2,
        "proj_contrast_w": 0.75, "proj_distinct_w": 0.15,
        "llm_vnorm": True, "llm_line_w": 0.20, "llm_block": 12,
    },

    # 4. Wide Projector 0.60 + Exact Proven L3 cut (17.4% deep vis, ~79.6% compute saved!)
    "R8_4_WideP60_L3": {
        **MTKV_BASE, **KV_V2, **MI_SAFE,
        "projector_keep": 0.60, "llm_layer": 3, "llm_keep": 0.29,
        "small_tile_1": 0.85, "small_tile_3": 0.65, "small_llm_min_img": 220, "small_tile_first_only": True,
    },

    # 5. Wide Projector 0.70 + Exact Proven L3 cut (18.2% deep vis, ~77.8% compute saved! Star from CPU screen!)
    "R8_5_WideP70_L3": {
        **MTKV_BASE, **KV_V2, **MI_SAFE,
        "projector_keep": 0.70, "llm_layer": 3, "llm_keep": 0.26,
        "small_tile_1": 0.88, "small_tile_3": 0.70, "small_llm_min_img": 220, "small_tile_first_only": True,
    },

    # 6. Wide Projector 0.82 + Exact Proven L3 cut (18.0% deep vis, ~75.8% compute saved! High-accuracy Pareto point)
    "R8_6_WideP82_L3": {
        **MTKV_BASE, **KV_V2, **MI_SAFE,
        "projector_keep": 0.82, "llm_layer": 3, "llm_keep": 0.22,
        "small_tile_1": 0.90, "small_tile_3": 0.82, "small_llm_min_img": 220, "small_tile_first_only": True,
    },

    # 7. Wide Projector 0.70 + Proven L3 + Value-Weighted Attention + Line + Gentle MT coverage
    "R8_7_WideP70_L3_Sel": {
        **MTKV_BASE, **KV_V2, **MI_SAFE,
        "projector_keep": 0.70, "llm_layer": 3, "llm_keep": 0.26,
        "small_tile_1": 0.88, "small_tile_3": 0.70, "small_llm_min_img": 220, "small_tile_first_only": True,
        "llm_vnorm": True, "llm_line_w": 0.20, "llm_vis_w": 0.10, "llm_block": 12,
    },

    # 8. Clean r3a Projector (cell_reserve=2, NO edge_v1!) + L14 Single-Image ONLY (15.2% deep vis) + MTKV on MI
    "R8_8_CleanLate14_SI": {
        **MTKV_BASE, **KV_V2, **MI_SAFE,
        "projector_keep": 0.46, "llm_layer": 14, "llm_keep": 0.33, "llm_block": 10, "llm_vis_w": 0.12,
        "small_tile_1": 0.85, "small_tile_3": 0.60, "small_llm_min_img": 220, "small_tile_first_only": True,
    },
}


class Keep:
    def __init__(self, idx):
        self.idx = idx


class Merge:
    def __init__(self, tokens, groups):
        self.tokens = tokens
        self.groups = groups


def install_haick_shim():
    if "haick" not in sys.modules:
        sys.modules["haick"] = NS(Keep=Keep, Merge=Merge)


def discover_paths(data_root: str | Path):
    base = Path(data_root)
    dev = next((p for p in [base / "competition_data/dev", base / "dev"] if (p / "single_image.jsonl").exists()), None)
    if dev is None:
        dev = next((h.parent for h in base.rglob("single_image.jsonl") if h.parent.name == "dev"), None)
    assert dev is not None, f"Could not find dev/ under {base}"
    train_root = next((p for p in [dev.parent / "train_set", base / "train_set"] if (p / "train/single_image.jsonl").exists()), None)
    assert train_root is not None, f"Could not find train_set/ under {base}"
    model_dir = next((p for p in [dev.parent / "model/InternVL3_5-1B", base / "model/InternVL3_5-1B"] if (p / "config.json").exists()), None)
    if model_dir is None:
        hits = list(base.rglob("model.safetensors"))
        model_dir = hits[0].parent if hits else None
    assert model_dir is not None, f"Could not find InternVL3_5-1B under {base}"
    tools = next((p for p in [base / "dev_tools/dev_tools", base / "dev_tools", dev.parent.parent / "dev_tools/dev_tools"] if (p / "evaluate_dev.py").exists()), None)
    if tools is None:
        hits = list(base.rglob("evaluate_dev.py"))
        tools = hits[0].parent if hits else None
    assert tools is not None, f"Could not find dev_tools/ under {base}"
    return NS(dev=dev, train_root=train_root, model=model_dir, tools=tools, cache=tools / "dev_full_cache")


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dump_atomic(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class Budget:
    def __init__(self, kv_cap=math.inf):
        self.compute = 1.0
        self.memory = 1.0
        self._kv_cap = kv_cap

    def used_compute(self):
        return 0.0

    def used_memory(self):
        return 0.0

    def kv_cap(self, layer):
        return self._kv_cap


class LayerCache:
    __slots__ = ("k", "v", "ttype", "image_id", "turn_id", "birth", "cum", "last")

    def __init__(self, n_kv, hd, device, dtype):
        self.k = torch.empty(n_kv, 0, hd, device=device, dtype=dtype)
        self.v = torch.empty(n_kv, 0, hd, device=device, dtype=dtype)
        self.ttype = []
        self.image_id = torch.empty(0, dtype=torch.long, device=device)
        self.turn_id = torch.empty(0, dtype=torch.long, device=device)
        self.birth = torch.empty(0, dtype=torch.long, device=device)
        self.cum = torch.empty(0, dtype=torch.float32, device=device)
        self.last = None

    def __len__(self):
        return self.k.shape[1]

    def append(self, k, v, ttype, image_id, turn_id, birth):
        self.k = torch.cat([self.k, k], 1)
        self.v = torch.cat([self.v, v], 1)
        self.ttype = self.ttype + list(ttype)
        self.image_id = torch.cat([self.image_id, image_id])
        self.turn_id = torch.cat([self.turn_id, turn_id])
        self.birth = torch.cat([self.birth, birth])
        self.cum = torch.cat([self.cum, torch.zeros(k.shape[1], device=self.cum.device)])
        if self.last is not None:
            self.last = torch.cat([self.last, torch.zeros(k.shape[1], device=self.last.device)])

    def keep(self, idx):
        idx = torch.sort(idx.to(self.k.device).long()).values
        n = len(self)
        if idx.numel() != torch.unique(idx).numel() or (idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= n)):
            raise ValueError(f"Invalid Keep indices for cache len {n}")
        self.k, self.v = self.k[:, idx], self.v[:, idx]
        il = idx.tolist()
        self.ttype = [self.ttype[i] for i in il]
        self.image_id, self.turn_id, self.birth = self.image_id[idx], self.turn_id[idx], self.birth[idx]
        self.cum = self.cum[idx]
        if self.last is not None:
            self.last = self.last[idx]


class R8Engine:
    """Hook-aligned FP16 inference engine matching dev_full_cache FLOPs exactly."""

    def __init__(self, model_dir: Path, device: str, dtype=torch.float16, attn_chunk: int = 512):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        import transformers

        self.device = torch.device(device)
        self.dtype = dtype
        self.attn_chunk = attn_chunk
        self.proc = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        self.tok = self.proc.tokenizer
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        kw = {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_dir, low_cpu_mem_usage=True, local_files_only=True, **kw
        ).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.lm = self.model.model.language_model
        self.layers = self.lm.layers
        tc = self.model.config.text_config
        self.n_layers, self.d = tc.num_hidden_layers, tc.hidden_size
        self.n_h, self.n_kv, self.hd = tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim
        self.kv_bytes_per_tok_layer = 2 * self.n_kv * self.hd * 2
        self.img_id = self.tok.convert_tokens_to_ids(IMG_TOKEN)
        a0, mlp0 = self.layers[0].self_attn, self.layers[0].mlp
        self.layer_linear_params = sum(
            m.weight.numel() for m in (a0.q_proj, a0.k_proj, a0.v_proj, a0.o_proj, mlp0.gate_proj, mlp0.up_proj, mlp0.down_proj)
        )
        self.lm_head_params = self.model.lm_head.weight.numel()
        self.apply_rope = apply_rotary_pos_emb
        self.solution = None
        self.budget = Budget()
        self.caches = []
        self.step = 0
        self.stats = {}
        self.convention = "keep"

    def encode_images(self, images):
        out, tiles = [], []
        for img in images:
            pv = self.proc.image_processor(images=[img], max_patches=6, crop_to_patches=True, return_tensors="pt")["pixel_values"]
            pv = pv.to(self.device, self.dtype)
            with torch.inference_mode():
                feats = self.model.model.get_image_features(pv)
            if not isinstance(feats, torch.Tensor):
                feats = feats[0] if isinstance(feats, (list, tuple)) else getattr(feats, "pooler_output", feats)
                if isinstance(feats, (list, tuple)):
                    feats = torch.stack(list(feats))
            out.append(feats.reshape(-1, feats.shape[-1]))
            tiles.append(int(pv.shape[0]))
        return out, tiles, sum(tiles) * ENC_FLOPS_PER_TILE, sum(tiles) * PROJ_FLOPS_PER_TILE

    def _hook(self, fn, *args, n_elem=0):
        from torch.utils.flop_counter import FlopCounterMode
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with FlopCounterMode(display=False) as fc:
            r = fn(*args)
        self.stats["hook_flops"] += fc.get_total_flops() + 64.0 * n_elem
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.stats["hook_ms"] += 1000.0 * (time.perf_counter() - t0)
        return r

    @staticmethod
    def _apply_select(r, tokens):
        n = tokens.shape[0]
        if r is None:
            return tokens, torch.arange(n, device=tokens.device)
        name = type(r).__name__
        if name == "Keep":
            idx = r.idx if hasattr(r, "idx") else r[0]
            idx = torch.as_tensor(idx, device=tokens.device).long().reshape(-1)
            if idx.numel() != torch.unique(idx).numel() or (idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= n)):
                raise ValueError("Invalid Keep indices")
            idx = torch.sort(idx).values
            return tokens[idx], idx
        raise TypeError(f"Unsupported selection type {name}")

    def _forward(self, h, pos, ttype, image_id, turn_id, prefill, turn):
        dev, sol = self.device, self.solution
        last_len = h.shape[0]
        for li, layer in enumerate(self.layers):
            if prefill and sol is not None:
                info = NS(
                    token_type=list(ttype), image_id=image_id, patch_pos=None, grid_size=None,
                    turn_id=turn_id, layer=li, n_layers=self.n_layers, hidden_size=self.d,
                )
                r = self._hook(sol.select, f"llm_layer_{li}", h, info, self.budget, n_elem=h.shape[0])
                if r is not None:
                    h, idx = self._apply_select(r, h)
                    il = idx.tolist()
                    ttype = [ttype[i] for i in il]
                    image_id, turn_id = image_id[idx], turn_id[idx]
                    if self.convention == "H1b_repack_last_next":
                        pos = torch.arange(int(pos[0]), int(pos[0]) + len(il), device=dev)
                    else:
                        pos = pos[idx]
                    self.stats.setdefault("cuts", []).append([li, int(len(il))])
            n = h.shape[0]
            last_len = n
            if prefill:
                self.stats.setdefault("layer_tokens", []).append(n)
            cache = self.caches[li]
            L_old = len(cache)
            attn = layer.self_attn
            x = layer.input_layernorm(h)
            q = attn.q_norm(attn.q_proj(x).view(n, self.n_h, self.hd)).transpose(0, 1)
            k = attn.k_norm(attn.k_proj(x).view(n, self.n_kv, self.hd)).transpose(0, 1)
            v = attn.v_proj(x).view(n, self.n_kv, self.hd).transpose(0, 1)
            cos, sin = self.lm.rotary_emb(v, pos[None])
            q, k = self.apply_rope(q[None], k[None], cos, sin)
            q, k = q[0], k[0]
            cache.append(k, v, ttype, image_id, turn_id, torch.full((n,), self.step, device=dev, dtype=torch.long))
            L = len(cache)
            K = cache.k.repeat_interleave(self.n_h // self.n_kv, 0)
            V = cache.v.repeat_interleave(self.n_h // self.n_kv, 0)
            outs = []
            for s in range(0, n, self.attn_chunk):
                e = min(n, s + self.attn_chunk)
                sc = torch.matmul(q[:, s:e].float(), K.float().transpose(1, 2)) * attn.scaling
                qi = torch.arange(s, e, device=dev)[:, None] + L_old
                kj = torch.arange(L, device=dev)[None]
                sc = sc.masked_fill(kj > qi, float("-inf"))
                p = torch.softmax(sc, -1)
                pm = p.mean(0)
                cache.cum += pm.sum(0)
                if e == n:
                    cache.last = pm[-1].clone()
                outs.append(torch.matmul(p.to(V.dtype), V))
                self.stats["flops_attn"] += 4.0 * self.n_h * self.hd * (e - s) * L
            o = torch.cat(outs, 1).transpose(0, 1).reshape(n, self.n_h * self.hd)
            h = h + attn.o_proj(o)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            self.stats["flops_linear"] += 2.0 * self.layer_linear_params * n
        return self.lm.norm(h[-1:]), last_len

    def _logits(self, hn):
        self.stats["flops_head"] += 2.0 * self.lm_head_params
        return self.model.lm_head(hn).float()[0]

    def _evict_all(self, during_decode, turn, disable_evict=False):
        sol = self.solution
        if disable_evict or sol is None or not hasattr(sol, "evict"):
            return
        for li, cache in enumerate(self.caches):
            n = len(cache)
            if during_decode and n <= self.budget.kv_cap(li):
                continue
            tt_pass = list(cache.ttype)
            img_id_pass = cache.image_id
            if self.convention == "history_relabel" and turn >= 2:
                tt_pass = ["history" if int(cache.turn_id[j]) < turn else tt_pass[j] for j in range(n)]
                img_id_pass = [None if int(cache.image_id[j]) < 0 else int(cache.image_id[j]) for j in range(n)]
            elif self.convention == "H3_img_id_zero_for_text":
                img_id_pass = cache.image_id.clamp_min(0)
            ci = NS(
                length=n, token_type=tt_pass, image_id=img_id_pass, turn_id=cache.turn_id,
                age=(self.step - cache.birth).clamp_min(0),
            )
            st = NS(cumulative=cache.cum, last=cache.last)
            r = self._hook(sol.evict, li, ci, st, self.budget, n_elem=n)
            if r is not None:
                cache.keep(torch.as_tensor(r.idx if hasattr(r, "idx") else r[0]))

    def _kv_bytes(self):
        return sum(len(c) for c in self.caches) * self.kv_bytes_per_tok_layer

    def _decode(self, logits, next_pos, turn, ref, max_new, emit_ref=False, disable_evict=False):
        dev = self.device
        forced = ref["generated_ids"] if ref else None
        gen, kl_rows, kv_trace, ref_rows = [], [], [], []
        for s in range(max_new):
            if ref is not None:
                if s >= len(forced):
                    break
                lp = torch.log_softmax(logits, -1)
                ids20 = torch.tensor(ref["ref_topk_ids"][s], device=dev)
                row = lp[ids20]
                rest = torch.log1p(-row.exp().sum().clamp(max=1.0 - 1e-7))
                kl_rows.append(row.tolist() + [rest.item()])
                nxt = int(forced[s])
            else:
                nxt = int(torch.argmax(logits))
                if emit_ref:
                    lp = torch.log_softmax(logits, -1)
                    top = torch.topk(lp, TOPK)
                    ref_rows.append((
                        top.indices.tolist(),
                        top.values.tolist(),
                        torch.log1p(-top.values.exp().sum().clamp(max=1.0 - 1e-7)).item(),
                    ))
            gen.append(nxt)
            kv_trace.append(self._kv_bytes())
            if nxt == EOS_ID or s == max_new - 1 or (forced is not None and s == len(forced) - 1):
                break
            self.step += 1
            hn, _ = self._forward(
                self.model.get_input_embeddings()(torch.tensor([nxt], device=dev)),
                torch.tensor([next_pos], device=dev), ["generated"],
                torch.tensor([-1], device=dev), torch.tensor([turn], device=dev), False, turn,
            )
            next_pos += 1
            logits = self._logits(hn)
            self._evict_all(during_decode=True, turn=turn, disable_evict=disable_evict)
        return gen, kl_rows, kv_trace, ref_rows, next_pos

    @torch.inference_mode()
    def run_sample(self, built, pre_encoded=None, max_new=32, teacher=None, history="own",
                   emit_ref=False, convention="keep", disable_evict=False):
        from PIL import Image
        dev = self.device
        self.convention = convention
        self.caches = [LayerCache(self.n_kv, self.hd, dev, self.dtype) for _ in range(self.n_layers)]
        self.budget = Budget(math.inf)
        self.step = 0
        next_pos = 0
        prev_last, prev_eos = None, True
        out, sol = [], self.solution

        for t in built["turns"]:
            turn = t["turn"]
            self.stats = dict(hook_flops=0.0, hook_ms=0.0, flops_linear=0.0, flops_attn=0.0, flops_head=0.0, cuts=[])
            if self.device.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            if turn > 1 and sol is not None and hasattr(sol, "on_new_turn"):
                self._hook(sol.on_new_turn, turn, NS(turn_id=turn), self.budget)

            content = "".join(IMG_TOKEN + "\n" for _ in t["images"]) + t["prompt"]
            text = f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"
            if turn > 1:
                text = ("" if prev_eos else "<|im_end|>") + "\n" + text

            if pre_encoded is not None and turn in pre_encoded:
                feats, tiles, f_enc, f_proj = pre_encoded[turn]
            elif t["images"]:
                imgs = [Image.open(p).convert("RGB") for p in t["images"]]
                feats, tiles, f_enc, f_proj = self.encode_images(imgs)
            else:
                feats, tiles, f_enc, f_proj = [], [], 0.0, 0.0

            kept = []
            for i, f in enumerate(feats):
                if sol is not None:
                    n = f.shape[0]
                    g = int(round(math.sqrt(n // tiles[i])))
                    rc = torch.stack(torch.meshgrid(torch.arange(g), torch.arange(g), indexing="ij"), -1).reshape(-1, 2)
                    info = NS(
                        token_type=["image"] * n, image_id=i, patch_pos=rc.repeat(tiles[i], 1).to(dev),
                        grid_size=(g, g), turn_id=turn, layer=None, n_layers=self.n_layers, hidden_size=self.d,
                        n_tiles=tiles[i],
                    )
                    r = self._hook(sol.select, "projector", f, info, self.budget, n_elem=n)
                    f_sel, key = self._apply_select(r, f)
                    kept.append((f_sel, key, n))
                else:
                    kept.append((f, torch.arange(f.shape[0], device=dev), f.shape[0]))

            parts = text.split(IMG_TOKEN)
            ids, ttype, image_id, offs = [], [], [], []
            if prev_last is not None:
                ids.append(prev_last); ttype.append("generated"); image_id.append(-1)
            for j, ptxt in enumerate(parts):
                if j > 0:
                    f_sel, key, n_orig = kept[j - 1]
                    for tk in self.tok.convert_tokens_to_ids(["<img>"]):
                        ids.append(tk); ttype.append("prompt"); image_id.append(-1)
                    offs.append((len(ids), f_sel, key))
                    ids += [self.img_id] * f_sel.shape[0]
                    ttype += ["image"] * f_sel.shape[0]
                    image_id += [j - 1] * f_sel.shape[0]
                    ptxt = "</img>" + ptxt
                enc = self.tok(ptxt, add_special_tokens=False)["input_ids"]
                ids += enc; ttype += ["prompt"] * len(enc); image_id += [-1] * len(enc)

            ids_t = torch.tensor(ids, device=dev)
            h = self.model.get_input_embeddings()(ids_t)
            pos_start = next_pos
            pos = torch.arange(pos_start, pos_start + len(ids), device=dev)
            for st_i, f_sel, _ in offs:
                h[st_i:st_i + f_sel.shape[0]] = f_sel.to(h.dtype)

            hn, last_len = self._forward(
                h, pos, ttype, torch.tensor(image_id, device=dev),
                torch.full((len(ids),), turn, device=dev, dtype=torch.long), True, turn,
            )
            next_pos = pos_start + (last_len if convention == "H1b_repack_last_next" else len(ids))

            logits = self._logits(hn)
            self._evict_all(during_decode=False, turn=turn, disable_evict=disable_evict)

            ref = teacher.get(turn) if teacher else None
            if ref is not None and history == "own":
                if self.device.type == "cuda":
                    torch.cuda.synchronize(dev)
                probe_t0 = time.perf_counter()
                snap_caches = []
                for c in self.caches:
                    cc = copy.copy(c)
                    cc.cum = c.cum.clone()
                    cc.ttype = list(c.ttype)
                    snap_caches.append(cc)
                snap = (snap_caches, self.step, next_pos, copy.deepcopy(self.stats))
                kl_rows = self._decode(logits, next_pos, turn, ref, len(ref["generated_ids"]), disable_evict=disable_evict)[1]
                self.caches, self.step, next_pos, self.stats = snap
                if self.device.type == "cuda":
                    torch.cuda.synchronize(dev)
                t0 += time.perf_counter() - probe_t0
                gen, _, kv_trace, ref_rows, next_pos = self._decode(logits, next_pos, turn, None, max_new, emit_ref=emit_ref, disable_evict=disable_evict)
            else:
                gen, kl_rows, kv_trace, ref_rows, next_pos = self._decode(logits, next_pos, turn, ref, max_new, emit_ref=emit_ref, disable_evict=disable_evict)

            self.step += 1
            prev_last, prev_eos = gen[-1], (gen[-1] == EOS_ID)
            if prev_eos:
                prev_last = EOS_ID
            if self.device.type == "cuda":
                torch.cuda.synchronize(dev)
            ms = 1000.0 * (time.perf_counter() - t0)
            st = self.stats
            flops_llm = st["flops_linear"] + st["flops_attn"] + st["flops_head"]
            line = {
                "sample_id": built["sample_id"],
                "turn": turn,
                "prediction": self.tok.decode(gen, skip_special_tokens=True).strip(),
                "flops": f_enc + f_proj + flops_llm + st["hook_flops"],
                "flops_encoder": f_enc,
                "kv_mem_mean_bytes": sum(kv_trace) / max(1, len(kv_trace)),
                "latency_ms": ms,
                "hook_ms": st["hook_ms"],
                "hook_flops": st["hook_flops"],
                "n_image_orig": sum(k[2] for k in kept),
                "n_image_kept_proj": sum(k[0].shape[0] for k in kept),
                "cuts": st.get("cuts", []),
                "n_gen": len(gen),
            }
            if ref is not None:
                line["kl_sol_logprobs"] = kl_rows
            if emit_ref and ref_rows:
                line["generated_ids"] = gen
                line["ref_topk_ids"] = [r[0] for r in ref_rows]
                line["ref_topk_logprobs"] = [r[1] for r in ref_rows]
                line["ref_rest_logmass"] = [r[2] for r in ref_rows]
            out.append(line)
        return out


def mark_turn(row, rec, ref, ev_mod):
    m = rec.get("metric")
    if m == "kl_score":
        sol_rows = row.get("kl_sol_logprobs")
        if sol_rows is None:
            return None, 1.0
        ref_rows = ev_mod.ref_kl_rows(ref)
        return ev_mod.kl_mark(ref_rows, sol_rows), 1.0
    ans = [str(a) for a in (rec["turns"][row["turn"] - 1].get("answer") or [])]
    if not ans:
        return None, None
    fn = ev_mod.MARKERS.get(m, ev_mod.mark_exact_match)
    return fn(str(row.get("prediction") or ""), ans), fn(str(ref.get("prediction") or ""), ans)


def score_composite(agg, ev_mod):
    present = [n for n in ev_mod.WEIGHTS if n in agg and agg[n].get("A") is not None]
    wsum = sum(ev_mod.WEIGHTS[n] for n in present)
    acc = sum(ev_mod.WEIGHTS[n] * agg[n]["A"] for n in present) / max(wsum, 1e-12)
    cs = max(0.0, 1.0 - max(agg[n]["C"] for n in present))
    ms = max(0.0, 1.0 - max(agg[n]["M"] for n in present))
    lat = [(ev_mod.WEIGHTS[n], agg[n]["L"]) for n in present if agg[n].get("L") is not None]
    sd = sum(w * r for w, r in lat) / sum(w for w, _ in lat) if lat else None
    pen = 0.0 if sd is None else min(ev_mod.SLOW_MAX, max(0.0, ev_mod.SLOW_RATE * (sd - ev_mod.SLOW_FREE)))
    cp = min(1.0, ev_mod.part(cs, ev_mod.COMPUTE_MIN) / ev_mod.COMPUTE_TARGET)
    mp = min(1.0, ev_mod.part(ms, ev_mod.MEMORY_MIN) / ev_mod.MEMORY_TARGET)
    score = 100.0 * (acc ** ev_mod.ACCURACY_POWER) * (ev_mod.W_COMPUTE * cp + ev_mod.W_MEMORY * mp) * (1.0 - pen)
    return dict(A=acc, compute_saved=cs, memory_saved=ms, compute_part=cp, memory_part=mp, slowdown=sd, penalty=pen, score=score)


def paired_bootstrap_ci(sol_cl, ref_cl, n_boot=2000, seed=42):
    keys = sorted(set(sol_cl) & set(ref_cl))
    if not keys:
        return (0.0, 0.0, 0.0)
    diffs = [(sum(sol_cl[k]) - sum(ref_cl[k])) / max(1, len(sol_cl[k])) for k in keys]
    mean_d = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    m = len(diffs)
    boots = sorted(sum(diffs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n_boot))
    return (mean_d, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)])


def package_candidate(name: str, cfg: dict, solution_path: Path, out_dir: Path, method_md: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    zpath = out_dir / f"HAICK_Transformers_r8_{name}.zip"
    manifest = {
        "team": "Transformers",
        "method_type": "heuristic",
        "stages": ["projector", "llm", "kv_cache"] if float(cfg.get("llm_keep", 1.0)) < 1.0 or cfg.get("adapt_mode", "none") != "none" else ["projector", "kv_cache"],
        "uses_weights": False,
        "seed": 42,
    }
    clean_cfg = {k: v for k, v in cfg.items() if k not in ("method_type", "uses_weights", "stages")}
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("solution.py", solution_path.read_text(encoding="utf-8"))
        zf.writestr("manifest.yaml", yaml.safe_dump(manifest, sort_keys=False))
        zf.writestr("config.yaml", yaml.safe_dump(clean_cfg, sort_keys=False))
        zf.writestr("METHOD.md", method_md)
    sha = sha256_bytes(zpath.read_bytes())
    return {"zip": str(zpath), "sha256": sha, "bytes": zpath.stat().st_size}
