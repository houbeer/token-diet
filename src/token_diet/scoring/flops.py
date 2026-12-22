"""Analytic compute / KV-memory model of InternVL3.5-1B's language-model side.

Matches the accounting of the competition's full-model reference cache, which the Claude track
verified to zero relative error on 40 dev samples, and Gemini later verified on all 670 dev turns:

* per LLM layer and forward: ``2 * P_lin * n_new + 4 * n_heads * head_dim * n_new * n_kv``
  with ``P_lin = 15,728,640`` linear parameters per layer, 16 query heads of dimension 128;
* 28 layers; LM head ``2 * 1024 * 151,936`` once per forward; the final generated token is not fed;
* projector ``2 * 256 * (4096 + 1024) * 1024`` FLOPs per tile (counted, unaffected by pruning);
* the vision encoder (723,593,035,776 FLOPs per tile) is excluded from the score on both sides;
* KV cache: 8 KV heads x 128 dims x (K and V) x fp16 = 4,096 bytes per token per layer.

The model is a planning tool (e.g. "how much does keeping 42% of a 7-tile document cost?");
official FLOPs and memory are always measured by the organizers' harness.
"""
from __future__ import annotations

from dataclasses import dataclass

N_LAYERS = 28
LINEAR_PARAMS_PER_LAYER = 15_728_640
N_HEADS, HEAD_DIM = 16, 128
LM_HEAD = 2 * 1024 * 151_936
PROJECTOR_PER_TILE = 2 * 256 * (4096 + 1024) * 1024
ENCODER_PER_TILE = 723_593_035_776
KV_BYTES_PER_TOKEN_LAYER = 2 * 8 * 128 * 2


def layer_flops(n_new: int, n_kv: int) -> float:
    return 2.0 * LINEAR_PARAMS_PER_LAYER * n_new + 4.0 * N_HEADS * HEAD_DIM * n_new * n_kv


@dataclass(frozen=True)
class TurnCost:
    llm_flops: float          # language-model side, incl. projector and LM head
    kv_mean_tokens: float     # mean live cache size (tokens per layer) during generation


def single_turn_cost(n_text: int, n_image_per_layer: list[int] | int, n_tiles: int,
                     n_generated: int, kv_per_layer_after_prefill: list[int] | None = None) -> TurnCost:
    """Cost of one single-turn prompt with a per-layer number of surviving image tokens.

    ``n_image_per_layer``: an int (same at every layer, e.g. projector-only pruning) or a list of
    28 ints (e.g. a cut before layer k). ``kv_per_layer_after_prefill``: cache size per layer after
    eviction (defaults to no eviction).
    """
    img = [n_image_per_layer] * N_LAYERS if isinstance(n_image_per_layer, int) else list(n_image_per_layer)
    assert len(img) == N_LAYERS
    prefill = sum(layer_flops(n_text + m, n_text + m) for m in img) + LM_HEAD
    kv0 = list(kv_per_layer_after_prefill) if kv_per_layer_after_prefill else [n_text + m for m in img]
    decode = 0.0
    for step in range(max(0, n_generated - 1)):   # the last generated token is not fed back
        decode += sum(layer_flops(1, kv + step + 1) for kv in kv0) + LM_HEAD
    total = prefill + decode + PROJECTOR_PER_TILE * n_tiles
    mean_kv = sum(kv0) / N_LAYERS + max(0, n_generated - 1) / 2.0
    return TurnCost(total, mean_kv)


def compute_saved(candidate: TurnCost, full: TurnCost) -> float:
    return 1.0 - candidate.llm_flops / full.llm_flops


def memory_saved(candidate: TurnCost, full: TurnCost) -> float:
    return 1.0 - candidate.kv_mean_tokens / full.kv_mean_tokens
