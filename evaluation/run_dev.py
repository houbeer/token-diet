"""Run a solution on dev samples through the local hook-emulating harness.

Writes one JSON line per (sample, turn) in the format of the official ``evaluate_dev.py``
(prediction, FLOPs incl. encoder, mean KV bytes, latency, and teacher-forced ``kl_sol_logprobs``
for multi-turn samples), so the official scorer can grade the run:

    # 1) run (CPU works but is slow: about 1 minute per 7-tile image)
    python evaluation/run_dev.py --data-root <workspace> --solution submissions/winning \
        --setting single --limit 2 --device cpu --dtype float32 --out runs/smoke.jsonl
    # 2) score (organizers' script, not redistributed here)
    python <workspace>/dev_tools/dev_tools/evaluate_dev.py \
        --dev <workspace>/competition_data/dev --predictions runs/smoke.jsonl

``--solution`` is a folder with ``solution.py`` (+ optional ``config.yaml``), e.g. the exact
winning submission, any folder under ``submissions/history/``, or ``clean`` for
``token_diet.solution`` with ``configs/winning.yaml``.

Requires the competition files (model, dev split, dev_tools), which are not part of this
repository. The harness is a local emulation: official FLOPs, memory and time are measured by the
organizers' runner, whose source was never published.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE / "harness"), str(REPO / "src")]


def load_solution(spec: str, engine):
    if spec == "clean":
        from token_diet.solution import TokenDietSolution

        sol, cfg = TokenDietSolution(), yaml.safe_load((REPO / "configs/winning.yaml").read_text())
    else:
        folder = Path(spec)
        mod = engine.load_module(folder / "solution.py", "candidate_solution")
        sol = mod.Solution()
        cfg_file = folder / "config.yaml"
        cfg = yaml.safe_load(cfg_file.read_text()) if cfg_file.exists() else {}
    return sol, cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-root", type=Path, required=True, help="competition workspace (model, dev, dev_tools)")
    ap.add_argument("--solution", default="submissions/winning")
    ap.add_argument("--setting", choices=["single", "multi_image", "multi_turn", "all"], default="single")
    ap.add_argument("--ids", nargs="*", default=None, help="explicit sample ids (overrides --setting/--limit)")
    ap.add_argument("--limit", type=int, default=0, help="first N samples of the setting (0 = all)")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", choices=["float16", "float32", "bfloat16"], default="float16")
    ap.add_argument("--threads", type=int, default=3, help="CPU threads (keep low on a laptop)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    import engine as E  # evaluation/harness/engine.py

    torch.set_num_threads(a.threads)
    paths = E.discover_paths(a.data_root.expanduser())
    E.install_haick_shim()
    mp = E.load_module(paths.tools / "make_prompts.py", "make_prompts")
    ev = E.load_module(paths.tools / "evaluate_dev.py", "evaluate_dev")
    ref = ev.load_cache(paths.cache)

    files = {"single": "single_image.jsonl", "multi_image": "multi_image.jsonl", "multi_turn": "multi_turn.jsonl"}
    chosen = files if a.setting == "all" else {a.setting: files[a.setting]}
    samples = []
    for setting, f in chosen.items():
        recs = [json.loads(line) for line in open(paths.dev / f)]
        samples += recs[: a.limit] if a.limit else recs
    if a.ids:
        allrecs = [json.loads(line) for f in files.values() for line in open(paths.dev / f)]
        samples = [r for r in allrecs if r["id"] in set(a.ids)]

    eng = E.R8Engine(paths.model, a.device, getattr(torch, a.dtype))
    sol, cfg = load_solution(a.solution, E)
    sol.setup(eng.model, eng.proc, cfg, "")       # one instance reused across samples, like the official runner
    eng.solution = sol

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fo:
        for rec in samples:
            t0 = time.time()
            built = mp.build(dict(rec), paths.dev)
            is_mt = rec["setting"] == "multi_turn"
            teacher = {t: ref[(rec["id"], t)] for t in range(1, len(rec["turns"]) + 1)} if is_mt else None
            for line in eng.run_sample(built, max_new=32, teacher=teacher, history="own"):
                fo.write(json.dumps(line) + "\n")
                print(f"{line['sample_id']} t{line['turn']}: {line['prediction'][:40]!r} "
                      f"| full model: {ref[(line['sample_id'], line['turn'])]['prediction'][:40]!r} "
                      f"| {time.time() - t0:.0f}s", flush=True)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
