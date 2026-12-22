"""The competition's hook return types, and a local stand-in for the ``haick`` package.

The official evaluation environment provides a ``haick`` module exposing ``Keep`` and ``Merge``.
It was never distributed to participants, so local code needs a stand-in with the documented
interface (``Keep(idx)``: 1-D LongTensor of positions to keep; ``Merge(tokens, groups)``).
:func:`ensure_haick` registers this stand-in only when no real ``haick`` is importable.
"""
from __future__ import annotations

import sys
import types
from dataclasses import dataclass

import torch


@dataclass
class Keep:
    """Keep the listed positions (any order, no duplicates). Everything else is removed."""

    idx: torch.Tensor


@dataclass
class Merge:
    """Replace groups of positions by new tokens (unused by this project's methods)."""

    tokens: torch.Tensor
    groups: list


def ensure_haick() -> types.ModuleType:
    """Return the importable ``haick`` module, registering the local stand-in if needed."""
    try:
        import haick  # noqa: F401

        return sys.modules["haick"]
    except ImportError:
        mod = types.ModuleType("haick")
        mod.Keep, mod.Merge = Keep, Merge
        mod.__doc__ = "Local stand-in for the official haick package (token_diet.hooks)."
        sys.modules["haick"] = mod
        return mod
