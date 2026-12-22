"""Scoring rule and analytic cost model; consistency with the recorded official results."""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from token_diet.scoring import competition as C
from token_diet.scoring import flops as F

OFFICIAL = Path(__file__).resolve().parents[1] / "results" / "official_leaderboard.csv"


def test_saving_parts():
    assert C.saving_part(0.90, 0.4) == 1.0 and C.saving_part(0.95, 0.5) == 1.0
    assert C.saving_part(0.45, 0.4) == pytest.approx(0.5)
    assert C.saving_part(0.20, 0.4) == pytest.approx(0.04 / 0.4 / 0.9)  # quadratic below threshold


def test_accuracy_caps_each_setting():
    assert C.accuracy(1.2, 1.0, 0.5) == pytest.approx(0.5 + 0.25 + 0.125)


def test_slowness_penalty():
    assert C.slowness_penalty(1.4) == 0.0
    assert C.slowness_penalty(2.0) == pytest.approx(0.125)
    assert C.slowness_penalty(5.0) == 0.30


def _official_rows():
    with OFFICIAL.open() as f:
        return [r for r in csv.DictReader(f) if r["public_score"] and r["single_pct"]]


def test_official_rows_imply_a_plausible_memory_saving():
    """Every recorded result is reproducible by the formula with a memory saving near 90%."""
    rows = _official_rows()
    assert len(rows) == 13
    for r in rows:
        A = C.accuracy(float(r["single_pct"]) / 100, float(r["multi_image_pct"]) / 100, float(r["multi_turn_pct"]) / 100)
        # the recorded overall accuracy matches the per-setting values (rounded to 0.1 pp)
        assert abs(100 * A - float(r["overall_A_pct"])) < 0.06, r["submission"]
        m = C.implied_memory_saved(float(r["public_score"]), A, float(r["compute_saved_pct"]) / 100)
        assert m is not None and 0.5 <= m <= 0.9, r["submission"]


def test_combined_score_discrepancy_is_as_documented():
    """docs/winning_solution.md: the reported total is not 0.3 public + 0.7 private (left unresolved)."""
    (r,) = [x for x in _official_rows() if x["submission"] == "159"]
    pub, priv, total = float(r["public_score"]), float(r["private_score"]), float(r["final_score"])
    blend = 0.3 * pub + 0.7 * priv
    assert abs(blend - 70.11907879213840) < 1e-9
    assert abs((total - blend) - 0.09870087363544) < 1e-9


def test_flop_model_scales_with_tokens():
    full = F.single_turn_cost(60, 7 * 256, 7, 5)
    pruned = F.single_turn_cost(60, int(0.28 * 7 * 256), 7, 5)
    saved = F.compute_saved(pruned, full)
    assert 0.72 < saved < 0.80  # 28% of tokens at every layer; real 7-tile photo measured 76.7%
    cut = F.single_turn_cost(60, [int(0.40 * 1792)] * 3 + [int(0.18 * 1792)] * 25, 7, 5)
    assert F.compute_saved(cut, full) > saved  # the old layer-3 cut was cheaper
