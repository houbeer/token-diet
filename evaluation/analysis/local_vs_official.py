"""Local single-image retention vs. official public single-image retention.

Re-marks archived per-sample predictions (from the historical local GPU runs) with the official
dev marking functions, on two sample sets:

  * ``common80``: the single-image samples that every archived run covers (the 80 dev singles of
    the early "plan_a" / "dev_medium" subset), so all arms are compared on identical inputs;
  * ``full``: all 637 dev single-image samples, for the arms that were run on the full dev split.

Retention = sum(candidate marks) / sum(full-model marks), uncapped, single-image setting only.
Official values are the public-leaderboard single-image retentions reported by the bot
(see results/official_leaderboard.csv).

The official ``evaluate_dev.py`` and the reference cache are competition files that this
repository does not redistribute; pass their location with ``--dev-tools``.

    python evaluation/analysis/local_vs_official.py \
        --data-root <workspace> --out results/local_vs_official.csv
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

# (arm, submission id, hook contract, prediction file relative to --data-root, official single %)
RUNS = [
    ("Grid40", 26, "projector only", "codex/results/round2/token-diet-r2/runs/gpu0-grid40_kv50-grid40_kv35-grid40-divkv/plan_a/grid40.jsonl", 92.9),
    ("DivKV v1", 30, "projector only", "codex/results/round2/token-diet-r2/runs/gpu0-grid40_kv50-grid40_kv35-grid40-divkv/plan_a/divkv.jsonl", 81.3),
    ("Progressive", 25, "projector + 1 LLM cut (L4)", "codex/results/round2/token-diet-r2/runs/gpu1-grid30_kv50-progressive_kv50-grid30-progressive/plan_a/progressive.jsonl", 81.8),
    ("DivKV v2 q8", 53, "projector + 1 LLM cut (L3)", "claude/results/round3/claude_runs/q8__full.jsonl", 83.7),
    ("r3a", 63, "projector + 1 LLM cut (L3)", "gemini/round7/results/r7/full_dev/r3a@keep.jsonl", 83.8),
    ("r4c", 73, "projector + 1 LLM cut (L3)", "claude/results/round4/claude_runs/r4c__full.jsonl", 83.8),
    ("Folio Line", 91, "routed: L0 + L14 cuts on text-rich images", "gemini/results/round6/r6/full_dev/folio_line@keep.jsonl", 86.1),
    ("G7", 106, "routed: L1 + L13 cuts on text-rich images", "gemini/results/round6/r6/full_dev/G7_L1PageR3a@keep.jsonl", 74.6),
    ("R7_1_MTKV", 119, "projector + 1 LLM cut (L3)", "gemini/round7/results/r7/full_dev/R7_1_MTKV@keep.jsonl", 83.9),
]


def load_evaluator(dev_tools: Path):
    spec = importlib.util.spec_from_file_location("evaluate_dev", dev_tools / "evaluate_dev.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_preds(path: Path) -> dict:
    out = {}
    for line in path.open():
        r = json.loads(line)
        if r.get("turn", 1) == 1 and r["sample_id"].startswith("single_image-"):
            out[r["sample_id"]] = r["prediction"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-root", type=Path, required=True, help="original competition workspace")
    ap.add_argument("--dev-tools", type=Path, default=None, help="folder with evaluate_dev.py and dev_full_cache/")
    ap.add_argument("--out", type=Path, default=Path("results/local_vs_official.csv"))
    a = ap.parse_args(argv)
    root = a.data_root.expanduser()
    tools = (a.dev_tools or root / "dev_tools/dev_tools").expanduser()
    ev = load_evaluator(tools)
    dev = ev.load_dev(root / "competition_data/dev")
    ref = ev.load_cache(tools / "dev_full_cache")

    def mark(sid, pred):
        d = dev[(sid, 1)]
        return ev.MARKERS[d["metric"]](str(pred or ""), d["answers"])

    preds = {name: read_preds(root / rel) for name, _, _, rel, _ in RUNS}
    common = sorted(set.intersection(*(set(p) for p in preds.values())))
    all_singles = sorted(k[0] for k, d in dev.items() if d["setting"] == "single")

    rows = []
    for name, sub, contract, rel, official in RUNS:
        p = preds[name]
        row = dict(arm=name, submission=sub, contract=contract, official_public_single=official, source=rel)
        for label, ids in (("common80", common), ("full", all_singles)):
            if not set(ids) <= set(p):
                row[f"local_{label}_single"] = ""
                row[f"n_{label}"] = ""
                continue
            sol = sum(mark(s, p[s]) for s in ids)
            full = sum(mark(s, ref[(s, 1)]["prediction"]) for s in ids)
            row[f"local_{label}_single"] = round(100 * sol / full, 1)
            row[f"n_{label}"] = len(ids)
        rows.append(row)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["arm", "submission", "contract", "n_common80", "local_common80_single", "n_full",
            "local_full_single", "official_public_single", "source"]
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['arm']:12s} #{r['submission']:<4} common80={r['local_common80_single']!s:>5} "
              f"full={r['local_full_single']!s:>5} official={r['official_public_single']}")
    print(f"common single-image samples: {len(common)}; wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
