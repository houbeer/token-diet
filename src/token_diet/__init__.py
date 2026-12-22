"""Token Diet: adaptive visual-token pruning and KV-cache eviction for InternVL3.5-1B.

First-place method of the HAICK 2026 VLM Token Pruning Optimisation Challenge (Team Transformers).
The exact submitted code lives in ``submissions/winning/``; this package is a modular,
equivalence-tested rewrite of it.
"""
__version__ = "1.0.0"

from .solution import WINNING_CONFIG, TokenDietSolution  # noqa: E402,F401
