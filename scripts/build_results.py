"""Rebuild the local-evaluation CSVs in results/ from the archived run summaries.

The historical GPU runs (Kaggle, 2x Tesla T4, fp16) wrote one ``summary.json`` per evaluation
stage. This script flattens them into three tables:

* ``results/local_gpu_runs.csv``  : one row per (round, split, arm, runner convention)
* ``results/task_breakdown.csv``  : marks and compute saved per task stratum
* ``results/dialogue_turns.csv``  : multi-turn KL mark by turn index (own-answer history)

It also copies each stage's human-readable ``report.txt`` to ``results/raw/<round>_<split>.txt``.

    python scripts/build_results.py --data-root <workspace>
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

STAGES = [
    # (round, split, folder relative to data root, description)
    ("R6", "screen", "gemini/results/round6/r6/screen", "150 train samples used to pick finalists"),
    ("R6", "holdout", "gemini/results/round6/r6/holdout", "300 untouched train samples (singles + multi-image)"),
    ("R6", "dialogue", "gemini/results/round6/r6/dialogue", "40 untouched train dialogues, own-answer history"),
    ("R6", "full_dev", "gemini/results/round6/r6/full_dev", "all 661 dev samples"),
    ("R6", "compat", "gemini/results/round6/r6/compat", "52 hard samples x 5 runner position conventions"),
    ("R7", "val_locked", "gemini/round7/results/r7/val_locked", "official val split, 293 samples, not used for tuning"),
    ("R7", "full_dev", "gemini/round7/results/r7/full_dev", "all 661 dev samples"),
    ("R7", "robustness", "gemini/round7/results/r7/robustness", "60 hard samples x 4 runner conventions"),
]


def pct(x):
    return "" if x is None else round(100 * x, 2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args(argv)
    root, out = a.data_root.expanduser(), a.out
    (out / "raw").mkdir(parents=True, exist_ok=True)
    runs, tasks, turns = [], [], []
    for rnd, split, rel, desc in STAGES:
        folder = root / rel
        summary = json.loads((folder / "summary.json").read_text())
        rows = summary if isinstance(summary, list) else list(summary.values())
        for r in rows:
            arm, _, conv = str(r["arm"]).partition("@")
            s = r.get("settings", {})
            get = lambda k: (s.get(k) or {}).get("A")  # noqa: E731
            runs.append(dict(round=rnd, split=split, arm=arm, convention=conv or "keep",
                             local_score=round(r["score"], 2) if r.get("score") is not None else "",
                             single_pct=pct(get("single")), multi_image_pct=pct(get("multi_image")),
                             multi_turn_pct=pct(get("multi_turn")), compute_saved_pct=pct(r.get("compute_saved")),
                             memory_saved_pct=pct(r.get("memory_saved")),
                             runtime_ratio=round(r["slowdown"], 3) if r.get("slowdown") else "",
                             split_description=desc, source=f"{rel}/summary.json"))
            for name, st in (r.get("strata") or {}).items():
                full = st.get("full") or 0
                tasks.append(dict(round=rnd, split=split, arm=arm, convention=conv or "keep", stratum=name,
                                  n=st.get("n"), mark=round(st.get("mark", 0), 3), full_model_mark=round(full, 3),
                                  retention_pct=round(100 * st["mark"] / full, 1) if full else "",
                                  compute_saved_pct=pct(st.get("comp_saved"))))
            for t, v in sorted((r.get("by_turn") or {}).items(), key=lambda kv: int(kv[0])):
                turns.append(dict(round=rnd, split=split, arm=arm, convention=conv or "keep", turn=int(t),
                                  n=v["n"], mean_kl_mark=round(v["mean"], 4)))
        rep = folder / "report.txt"
        if rep.exists():
            shutil.copyfile(rep, out / "raw" / f"{rnd.lower()}_{split}.txt")

    for name, rows in (("local_gpu_runs.csv", runs), ("task_breakdown.csv", tasks), ("dialogue_turns.csv", turns)):
        with (out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {out / name}: {len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
