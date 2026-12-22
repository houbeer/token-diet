"""Synthetic stand-ins for the runner's hook arguments, and a loader for archived solutions.

None of this needs the model: projector tokens are random vectors with controlled norms, and
``evict`` receives a synthetic cache description with random attention statistics. The shapes
follow the documented hook interface (token_type / image_id / turn_id / age per position).
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import yaml

from token_diet.hooks import ensure_haick

ROOT = Path(__file__).resolve().parents[1]
WINNING_DIR = ROOT / "submissions" / "winning"
HISTORY_DIR = ROOT / "submissions" / "history"
TILE = 256
N_LAYERS = 28


def load_solution_module(path: Path, name: str):
    """Import an archived ``solution.py`` (it does ``from haick import Keep``)."""
    ensure_haick()
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_config(folder: Path) -> dict:
    return yaml.safe_load((folder / "config.yaml").read_text())


def budget(kv_cap=math.inf):
    return NS(kv_cap=lambda layer: kv_cap, compute=1.0, memory=1.0,
              used_compute=lambda: 0.0, used_memory=lambda: 0.0)


def image_tokens(n_tiles: int, norm: float, gen: torch.Generator, d: int = 1024) -> torch.Tensor:
    """Random projected tokens for one image; the last tile (thumbnail) gets mean norm ``norm``."""
    x = torch.randn(TILE * n_tiles, d, generator=gen)
    x = torch.nn.functional.normalize(x, dim=-1)
    scale = 1.0 + 0.3 * torch.rand(x.shape[0], 1, generator=gen)
    x = x * scale
    x[-TILE:] = x[-TILE:] / x[-TILE:].norm(dim=-1).mean() * norm
    return x.half()


def projector_info(turn: int, image_id: int, n: int):
    return NS(turn_id=turn, image_id=image_id, token_type=["image"] * n, layer=None, n_layers=N_LAYERS)


def build_cache(kept_per_image: list[int], turns: int, text_per_turn: int = 30, answer_len: int = 20,
                history_relabel: bool = False, text_image_id=-1, images_turn: list[int] | None = None):
    """A cache layout: prompt header, then per image (tokens + wrapper), then turns of text.

    ``images_turn[i]`` is the turn in which image ``i`` was shown (default: all in turn 1).
    """
    images_turn = images_turn or [1] * len(kept_per_image)
    tt, ids, tu = ["prompt"] * 4, [text_image_id] * 4, [1] * 4
    for t in range(1, turns + 1):
        for i, k in enumerate(kept_per_image):
            if images_turn[i] == t:
                tt += ["image"] * k + ["prompt"] * 3
                ids += [i] * k + [text_image_id] * 3
                tu += [t] * (k + 3)
        tt += ["prompt"] * text_per_turn
        ids += [text_image_id] * text_per_turn
        tu += [t] * text_per_turn
        if t < turns:
            tt += ["generated"] * answer_len
            ids += [text_image_id] * answer_len
            tu += [t] * answer_len
    if history_relabel:
        tt = ["history" if u < turns else x for x, u in zip(tt, tu)]
    return tt, ids, tu


def cache_info(tt, ids, tu, turns: int, ids_as_list: bool = False, turn_none: bool = False):
    n = len(tt)
    turn = torch.tensor(tu)
    return NS(
        length=n,
        token_type=tt,
        image_id=list(ids) if ids_as_list else torch.tensor([-1 if v is None else v for v in ids]),
        turn_id=None if turn_none else turn,
        age=(turns - turn) * 20,
    )


def attn_stats(n: int, gen: torch.Generator, per_head: bool = False):
    shape = (16, n) if per_head else (n,)
    return NS(last=torch.rand(*shape, generator=gen), cumulative=torch.rand(*shape, generator=gen) * n)
