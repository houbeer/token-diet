"""The challenge's scoring rule, re-implemented from its public description.

    score = 100 * A^1.5 * (0.4 * P_c + 0.6 * P_m) * (1 - penalty)

* ``A = 0.50 A_single + 0.25 A_multi_image + 0.25 A_multi_turn``; each A_s is the candidate's
  mean mark divided by the full model's on the same samples, capped at 1.
* ``P_c`` / ``P_m`` come from the WORST setting's compute / KV-memory saving ``s``:
  ``part = s if s >= t else s^2 / t`` (t = 0.40 compute, 0.50 memory), then ``min(1, part/0.9)``.
* ``penalty = min(0.30, 0.25 * (runtime_ratio - 1.5))`` above 1.5x the baseline runtime.
* Multi-turn turns are marked ``exp(-KL / 0.3)`` against the full model's next-token
  distribution, teacher-forced on the full model's answer.

This module is written from the competition documentation for analysis and tests; it is not the
organizers' ``evaluate_dev.py`` (which this repository does not redistribute).
"""
from __future__ import annotations

import math

WEIGHTS = {"single": 0.50, "multi_image": 0.25, "multi_turn": 0.25}
COMPUTE_THRESHOLD, MEMORY_THRESHOLD = 0.40, 0.50
COMPUTE_WEIGHT, MEMORY_WEIGHT = 0.4, 0.6
FULL_CREDIT = 0.90
ACCURACY_POWER = 1.5
KL_TAU = 0.3


def saving_part(saved: float, threshold: float) -> float:
    """Credit for a saving fraction (0..1): quadratic below the threshold, full at >= 90%."""
    part = saved if saved >= threshold else saved * saved / threshold
    return min(1.0, part / FULL_CREDIT)


def accuracy(single: float, multi_image: float, multi_turn: float) -> float:
    """Weighted retention ``A`` from per-setting retentions (each capped at 1)."""
    r = {"single": single, "multi_image": multi_image, "multi_turn": multi_turn}
    return sum(WEIGHTS[k] * min(1.0, v) for k, v in r.items())


def slowness_penalty(runtime_ratio: float | None) -> float:
    if runtime_ratio is None:
        return 0.0
    return min(0.30, max(0.0, 0.25 * (runtime_ratio - 1.5)))


def score(A: float, compute_saved: float, memory_saved: float, runtime_ratio: float | None = None) -> float:
    """Official score from ``A`` and the worst-setting compute / memory savings (fractions)."""
    pc = saving_part(compute_saved, COMPUTE_THRESHOLD)
    pm = saving_part(memory_saved, MEMORY_THRESHOLD)
    return 100.0 * A ** ACCURACY_POWER * (COMPUTE_WEIGHT * pc + MEMORY_WEIGHT * pm) * (1.0 - slowness_penalty(runtime_ratio))


def implied_memory_saved(score_value: float, A: float, compute_saved: float,
                         tolerance: float = 0.005) -> float | None:
    """Invert the formula for the memory saving, assuming no penalty and ``m >= 50%``.

    Useful because the leaderboard reports score, retentions and compute saved, but not memory.
    Published retentions are rounded to 0.1 pp, so a result slightly above the 90% cap is clamped
    to 0.9 (full credit). Returns ``None`` if no saving in [0.5, 0.9] reproduces the score.
    """
    rf = score_value / (100.0 * A ** ACCURACY_POWER)
    pm = (rf - COMPUTE_WEIGHT * saving_part(compute_saved, COMPUTE_THRESHOLD)) / MEMORY_WEIGHT
    m = pm * FULL_CREDIT
    if FULL_CREDIT < m <= FULL_CREDIT + tolerance:
        return FULL_CREDIT
    return m if MEMORY_THRESHOLD <= m <= FULL_CREDIT else None


def kl_mark(kl: float) -> float:
    """Multi-turn mark for a mean KL divergence (nats per answer token)."""
    return math.exp(-kl / KL_TAU) if math.isfinite(kl) else 0.0
