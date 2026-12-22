"""Regenerate every figure in figures/ from the CSVs in results/ (no model, no GPU).

    pip install -e ".[figures]"
    python scripts/make_figures.py

Colour encodes the *hook contract* of a submission everywhere (fixed order, validated for
colour-vision deficiency): blue = projector-only pruning, orange = one cut inside the LLM,
aqua = several cuts inside the LLM on routed (text-rich) images. Every mark is also labelled
directly, so no figure depends on colour alone.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "figures"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CONTRACT = {"projector only": BLUE, "1 LLM cut": ORANGE, "2 LLM cuts (routed)": AQUA}
SUB_CONTRACT = {25: "1 LLM cut", 26: "projector only", 30: "projector only", 53: "1 LLM cut",
                63: "1 LLM cut", 73: "1 LLM cut", 91: "2 LLM cuts (routed)", 106: "2 LLM cuts (routed)",
                119: "1 LLM cut", 155: "1 LLM cut", 156: "1 LLM cut", 158: "projector only", 159: "projector only"}

plt.rcParams.update({
    "svg.hashsalt": "token-diet",  # stable element ids: unchanged figures give unchanged files
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "legend.frameon": False, "svg.fonttype": "none",
})


def rows(name):
    with (RES / name).open() as f:
        return list(csv.DictReader(f))


def save(fig, name, note=None):
    if note:
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        boxes = [a.get_tightbbox(r) for a in fig.axes]
        x0, y0 = min(b.x0 for b in boxes), min(b.y0 for b in boxes)
        fig.text(x0 / fig.bbox.width, (y0 - 6) / fig.bbox.height, note, fontsize=7.5, color=INK2,
                 ha="left", va="top")
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.svg|png")


def contract_legend(ax, loc="lower right", keys=None):
    for k in keys or CONTRACT:
        ax.scatter([], [], s=50, color=CONTRACT[k], label=k)
    ax.legend(loc=loc, fontsize=8.5, handletextpad=0.3)


# ------------------------------------------------------------------ 1. official submissions
def fig_official():
    r = [x for x in rows("official_leaderboard.csv") if x["public_score"]]
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    xs = np.arange(len(r))
    for i, x in enumerate(r):
        sub, s = int(x["submission"]), float(x["public_score"])
        c = CONTRACT[SUB_CONTRACT[sub]]
        ax.vlines(i, 55, s, color=c, linewidth=2)
        ax.scatter(i, s, s=70 if sub != 159 else 130, color=c, zorder=3, edgecolor=SURFACE, linewidth=2)
        ax.text(i, s + 0.6, f"{s:.2f}", ha="center", fontsize=8.5, color=INK, weight="bold" if sub in (155, 159) else None)
    short = {25: "Progressive", 26: "Grid40", 30: "DivKV v1", 53: "q8", 63: "r3a", 73: "r4c", 91: "Folio Line",
             106: "G7", 119: "MTKV", 155: "R8_2", 156: "R8_8", 158: "Final B", 159: "Final A"}
    ax.set_xticks(xs, [f"#{x['submission']}\n{short[int(x['submission'])]}" for x in r], fontsize=8)
    ax.set_ylim(55, 82)
    ax.set_ylabel("Public leaderboard score")
    ax.set_title("Official public scores of every Transformers submission with a recorded result", loc="left", fontsize=11)
    contract_legend(ax, loc="upper left")
    i155, i159 = [k for k, x in enumerate(r) if x["submission"] in ("155", "159")]
    ax.annotate("highest public score", xy=(i155 - 0.05, 77.7), xytext=(i155 - 1.2, 80.4), fontsize=8, color=INK,
                ha="right", va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.annotate("winning submission: 1st in the final\nranking (private 67.76, combined 70.22)", xy=(i159, 77.0),
                xytext=(i159 + 0.3, 79.6), fontsize=8, color=INK, ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    save(fig, "official_submissions",
         "Source: results/official_leaderboard.csv (official public leaderboard). Private and combined scores are known for #159 only.")


# ------------------------------------------------------------------ 2. local vs official single-image
def fig_transfer():
    r = rows("local_vs_official.csv")
    r.sort(key=lambda x: float(x["official_public_single"]))
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for i, x in enumerate(r):
        loc, off = float(x["local_common80_single"]), float(x["official_public_single"])
        c = CONTRACT["projector only" if x["contract"] == "projector only" else
                     "2 LLM cuts (routed)" if x["contract"].startswith("routed") else "1 LLM cut"]
        ax.plot([loc, off], [i, i], color=c, linewidth=2, alpha=0.55)
        ax.scatter(loc, i, s=64, facecolor=SURFACE, edgecolor=c, linewidth=2, zorder=3)
        ax.scatter(off, i, s=64, color=c, zorder=3)
        gap = off - loc
        ax.text(max(loc, off) + 1.0, i, f"{gap:+.1f} pp", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(r)), [f"#{x['submission']} {x['arm']}" for x in r], fontsize=9)
    ax.axvline(100, color=INK2, linewidth=0.8, linestyle=":")
    ax.set_xlim(70, 112)
    ax.set_xlabel("Single-image accuracy retention vs the full model (%)")
    ax.set_title("Local estimates over-predicted every submission that cut inside the LLM", loc="left", fontsize=11)
    for k, c in CONTRACT.items():
        ax.plot([], [], color=c, linewidth=2, label=k)
    ax.plot([], [], linestyle="none", label=" ")
    ax.scatter([], [], s=50, facecolor=SURFACE, edgecolor=INK2, linewidth=2, label="local: 80 dev singles, T4 GPU")
    ax.scatter([], [], s=50, color=INK2, label="official: public split")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5)
    save(fig, "local_vs_official_single",
         "Source: results/local_vs_official.csv (identical 80 dev single-image samples for all arms; uncapped retention). "
         "Labels give official minus local.")


# ------------------------------------------------------------------ 3. rank inversion
def fig_rank_inversion():
    runs = {(x["round"], x["split"], x["arm"], x["convention"]): x for x in rows("local_gpu_runs.csv")}
    off = {int(x["submission"]): float(x["public_score"]) for x in rows("official_leaderboard.csv") if x["public_score"]}
    arms = [("r3a", 63, ("R7", "full_dev", "r3a", "keep")), ("R7_1_MTKV", 119, ("R7", "full_dev", "R7_1_MTKV", "keep")),
            ("Folio Line", 91, ("R6", "full_dev", "folio_line", "keep")), ("G7", 106, ("R6", "full_dev", "G7_L1PageR3a", "keep"))]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for name, sub, key in arms:
        loc = float(runs[key]["local_score"])
        c = CONTRACT[SUB_CONTRACT[sub]]
        ax.plot([0, 1], [loc, off[sub]], color=c, linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.text(-0.04, loc, f"#{sub} {name}  {loc:.2f}", ha="right", va="center", fontsize=8.5)
        nudge = {119: 0.2, 63: -0.2}.get(sub, 0.0)
        ax.text(1.04, off[sub] + nudge, f"{off[sub]:.2f}  #{sub} {name}", ha="left", va="center", fontsize=8.5)
    ax.set_xlim(-0.75, 1.75)
    ax.set_xticks([0, 1], ["local: official scorer\non all 661 dev samples", "official: public\nleaderboard"])
    ax.set_ylabel("Score")
    ax.grid(axis="x", visible=False)
    ax.set_title("The local dev ranking inverted on the public split", loc="left", fontsize=11)
    save(fig, "rank_inversion",
         "Sources: results/local_gpu_runs.csv (R6/R7 full_dev, own-answer history, 2x T4) and results/official_leaderboard.csv.\n"
         "Different samples: dev has only 4 dialogues (13 turns), so the level shift is expected; the order is the finding.")


# ------------------------------------------------------------------ 4. accuracy vs compute (official)
def fig_pareto():
    r = [x for x in rows("official_leaderboard.csv") if x["single_pct"]]
    fig, ax = plt.subplots(figsize=(7.6, 5))
    a = np.linspace(0.70, 0.96, 200)
    for target in (60, 65, 70, 75, 80):
        # score = 100 A^1.5 (0.4 c/0.9 + 0.6 m/0.9) with m = 89.6% -> solve for c
        c = (target / (100 * a ** 1.5) - 0.6 * 0.896 / 0.9) * 0.9 / 0.4
        ok = (c > 0.6) & (c < 0.9)
        ax.plot(100 * c[ok], 100 * a[ok], color=INK2, linewidth=0.7, linestyle=(0, (2, 3)))
        vis = ok & (100 * c >= 63.2) & (100 * a <= 94.6)
        if vis.any():
            j = np.where(vis)[0][-1]
            ax.text(100 * c[j] + 0.1, 100 * a[j] + 0.25, f"score {target}", fontsize=7.5, color=INK2,
                    ha="left", va="bottom")
    for x in r:
        sub = int(x["submission"])
        cx, ay = float(x["compute_saved_pct"]), float(x["overall_A_pct"])
        ax.scatter(cx, ay, s=130 if sub == 159 else 70, color=CONTRACT[SUB_CONTRACT[sub]], zorder=3,
                   edgecolor=SURFACE, linewidth=1.5)
        dy = {63: 0.45, 73: -0.65, 119: 1.0, 53: -0.8, 26: -1.1, 155: 0.6, 159: 0.6, 158: -0.9}.get(sub, 0.5)
        left = sub == 91
        lab = f"#{sub} {float(x['public_score']):.2f}" + (" (winner)" if sub == 159 else "")
        ax.text(cx - 0.35 if left else cx + 0.35, ay + dy, lab, fontsize=8, color=INK,
                ha="right" if left else "left", weight="bold" if sub == 159 else None)
    ax.set_xlabel("Compute saved, worst setting (%)")
    ax.set_ylabel("Weighted accuracy retention A (%)")
    ax.set_xlim(63, 85)
    ax.set_ylim(74, 95)
    ax.set_title("Official accuracy-compute trade-off of the recorded submissions", loc="left", fontsize=11)
    contract_legend(ax, loc="upper right")
    save(fig, "accuracy_vs_compute",
         "Points: official public results. Dotted lines: analytic iso-score curves assuming 89.6% memory saved and no penalty\n"
         "(#26 and #25 did not evict, so their real memory saving and score are lower). Final-day values checked against Discord bot screenshots.")


# ------------------------------------------------------------------ 5. task heatmap
def fig_tasks():
    t = [x for x in rows("task_breakdown.csv") if x["round"] == "R7" and x["split"] == "full_dev"]
    arms = ["r3a", "R7_1_MTKV", "R7_6_Late14_p45", "R7_8_Late12_MTVis"]
    labels = {"r3a": "r3a (#63)\nL3 cut", "R7_1_MTKV": "MTKV (#119)\nL3 cut", "R7_6_Late14_p45": "Late14\nL14 cut",
              "R7_8_Late12_MTVis": "Late12 MTVis\nL12 cut"}
    strata = ["DocVQA", "ChartQA", "CountBench", "Counting_other", "General_EM_VQA", "MCQ", "multi_image", "dev_multi_turn"]
    by = {(x["arm"], x["stratum"]): x for x in t}
    M = np.array([[float(by[(a, s)]["retention_pct"]) for a in arms] for s in strata])
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    ax.imshow(np.minimum(M, 100), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(len(strata)):
        for j in range(len(arms)):
            v = M[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if min(v, 100) > 55 else INK)
    n = {s: by[(arms[0], s)]["n"] for s in strata}
    ax.set_yticks(range(len(strata)), [f"{s.replace('_', ' ')} (n={n[s]})" for s in strata], fontsize=8.5)
    ax.set_xticks(range(len(arms)), [labels[a] for a in arms], fontsize=8.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Dev retention by task: aggregate exact match hid the CountBench collapse", loc="left", fontsize=11)
    save(fig, "task_retention_heatmap",
         "Source: results/task_breakdown.csv (R7 full_dev, 2x T4, own-answer history). Retention = candidate marks / full-model marks;\n"
         "values above 100% occur when the pruned model fixes full-model errors. multi turn = 4 dialogues only.")


# ------------------------------------------------------------------ 6. dialogue turns
def fig_turns():
    d = [x for x in rows("dialogue_turns.csv") if x["round"] == "R7" and x["split"] == "val_locked"]
    get = lambda arm, conv: [(int(x["turn"]), float(x["mean_kl_mark"]), int(x["n"])) for x in d  # noqa: E731
                             if x["arm"] == arm and x["convention"] == conv]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), sharey=True)
    panels = [("With KV-cache eviction (as submitted)", [("r3a", "keep", ORANGE, "s", "--", "r3a (#63): L3 cut"),
                                                          ("R7_1_MTKV", "keep", ORANGE, "o", "-", "MTKV (#119): L3 cut + MT eviction"),
                                                          ("R7_0_Grid40KV", "keep", BLUE, "o", "-", "projector only + r3a eviction")]),
              ("Without eviction (visual pruning only)", [("R7_1_MTKV", "noevict", ORANGE, "o", "-", "L3 cut (r3a = MTKV here)"),
                                                         ("R7_0_Grid40KV", "noevict", BLUE, "o", "-", "projector only")])]
    for ax, (title, series) in zip(axes, panels):
        for arm, conv, c, mk, ls, lab in series:
            pts = get(arm, conv)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, marker=mk, linestyle=ls, linewidth=2,
                    markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.2)
            ax.text(5.12, pts[-1][1], lab, fontsize=8, va="center", color=INK)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xticks(range(1, 6), [f"T{t}\nn={n}" for t, _, n in get("r3a", "keep")])
        ax.set_xlim(0.8, 8.3)
    axes[0].set_ylabel("Mean multi-turn mark exp(-KL/0.3)")
    axes[0].set_ylim(0.5, 0.9)
    fig.suptitle("Later dialogue turns: the LLM-layer cut and eviction both cost accuracy (55 official val dialogues)",
                 x=0.01, ha="left", fontsize=11)
    save(fig, "dialogue_turns",
         "Source: results/dialogue_turns.csv (R7 val_locked, own-answer history, 2x T4). Few dialogues reach turn 5 (n=15), so later turns are noisy.")


# ------------------------------------------------------------------ 6b. final day
def fig_final_day():
    off = {int(x["submission"]): x for x in rows("official_leaderboard.csv") if x["public_score"]}
    subs = [(119, "#119 MTKV (before the final day)"), (155, "#155 R8_2 SmallTileSafe"), (156, "#156 R8_8 CleanLate14"),
            (158, "#158 Final B Uniform"), (159, "#159 Final A Adaptive (winner)")]
    panels = [("public_score", "Public score"), ("single_pct", "Single-image retention (%)"),
              ("multi_turn_pct", "Multi-turn retention (%)"), ("compute_saved_pct", "Compute saved, worst setting (%)")]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.4), sharey=True)
    ys = np.arange(len(subs))[::-1]
    for ax, (col, title) in zip(axes, panels):
        vals = [float(off[s][col]) for s, _ in subs]
        for y, (s, _), v in zip(ys, subs, vals):
            c = CONTRACT[SUB_CONTRACT[s]]
            ax.hlines(y, min(vals) - 0.15 * (max(vals) - min(vals)), v, color=GRID, linewidth=1)
            ax.scatter(v, y, s=110 if s == 159 else 60, color=c, zorder=3, edgecolor=SURFACE, linewidth=1.2)
            span = max(vals) - min(vals)
            ax.text(v + 0.06 * span, y, f"{v:.2f}" if col == "public_score" else f"{v:.1f}", fontsize=8, color=INK,
                    va="center")
        ax.set_title(title, loc="left", fontsize=9.5)
        span = max(vals) - min(vals)
        ax.set_xlim(min(vals) - 0.15 * span, max(vals) + 0.35 * span)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys, [lab for _, lab in subs], fontsize=8.5)
    fig.suptitle("Final day: the highest public score (#155) and the winning submission (#159) made different trade-offs",
                 x=0.01, ha="left", fontsize=11)
    contract_legend(axes[0], loc="lower left", keys=["projector only", "1 LLM cut"])
    save(fig, "final_day",
         "Source: results/official_leaderboard.csv (official public split; final-day values checked against Discord bot screenshots). "
         "Multi-image retention was 100% for all five.")


# ------------------------------------------------------------------ 7. token schedules (analytic)
def fig_schedules():
    L = np.arange(28)
    sched = [
        ("r3a / MTKV (#63, #119)", ORANGE, "-", np.where(L < 3, 0.40, 0.40 * 0.45)),
        ("Folio Line (#91), text-rich image", AQUA, "-", np.where(L < 14, 0.70, 0.70 * 0.20)),
        ("G7 (#106), text-rich image", AQUA, "--", np.where(L < 1, 1.0, np.where(L < 13, 0.60, 0.60 * 0.24))),
        ("Final A (#159), text-rich image", BLUE, "-", np.full(28, 0.42)),
        ("Final A (#159), photo", BLUE, "--", np.full(28, 0.28)),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for lab, c, ls, y in sched:
        ax.step(L, 100 * y, where="post", color=c, linestyle=ls, linewidth=2)
        nudge = {"r3a": 2.5, "Folio": -4.0}.get(lab.split()[0], 0.0)
        ax.text(27.6, 100 * y[-1] + nudge, f"{lab}  (mean {100 * y.mean():.0f}%)", fontsize=8, va="center", color=INK)
    ax.set_xlim(0, 27.5)
    ax.set_ylim(0, 105)
    ax.set_xlabel("LLM layer")
    ax.set_ylabel("Image tokens visible to the layer\n(% of the unpruned image)")
    ax.set_title("Where each design spends its visual tokens across the 28 LLM layers", loc="left", fontsize=11)
    save(fig, "token_schedules",
         "Analytic, from each archived config (7-tile image, fully text-rich routing level; small-image floors ignored). "
         "Not a measurement.\nThe mean over layers is a proxy for prefill compute on image tokens.")


# ------------------------------------------------------------------ 8. learned vs heuristic
def fig_learned():
    runs = {(x["split"], x["arm"]): x for x in rows("local_gpu_runs.csv") if x["round"] == "R6" and x["convention"] == "keep"}
    splits = [("screen", "screen\n150 train (selection)"), ("holdout", "holdout\n300 untouched train"),
              ("full_dev", "full dev\n637 singles")]
    arms = [("r3a", "r3a (#63): heuristic, L3 cut", ORANGE, "o", True),
            ("G7_L1PageR3a", "G7 (#106): heuristic page score, L1+L13", AQUA, "o", True),
            ("G3_L1GappedLearned", "G3: learned layer-1 scorer, L1+L13", AQUA, "D", False)]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for k, (arm, lab, c, mk, filled) in enumerate(arms):
        ys = [float(runs[(s, arm)]["single_pct"]) for s, _ in splits]
        xs = np.arange(len(splits)) + (k - 1) * 0.12
        ax.plot(xs, ys, color=c, linewidth=1.2, alpha=0.5)
        ax.scatter(xs, ys, s=64, marker=mk, color=c if filled else SURFACE, edgecolor=c, linewidth=2, zorder=3, label=lab)
        for x, y in zip(xs, ys):
            ax.text(x - 0.05 if k == 1 else x + 0.05, y + 0.6, f"{y:.1f}", fontsize=7.5, color=INK,
                    ha="right" if k == 1 else "left")
    ax.axhline(74.6, color=AQUA, linewidth=1, linestyle=":")
    ax.text(2.35, 75.2, "G7 official: 74.6", fontsize=8, color=INK)
    ax.set_xticks(range(len(splits)), [s[1] for s in splits], fontsize=8.5)
    ax.set_xlim(-0.4, 2.9)
    ax.set_ylabel("Single-image retention (%)")
    ax.set_ylim(70, 100)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5)
    ax.set_title("A learned token scorer did not beat the heuristic on independent data", loc="left", fontsize=11)
    save(fig, "learned_vs_heuristic",
         "Source: results/local_gpu_runs.csv (R6, 2x T4). The learned scorer captured ~76% of target attention mass at 40% keep (5-fold OOF),\n"
         "yet answer accuracy did not improve over the heuristic on the holdout or on dev.")


if __name__ == "__main__":
    for f in (fig_official, fig_transfer, fig_rank_inversion, fig_pareto, fig_tasks, fig_turns, fig_final_day, fig_schedules,
              fig_learned):
        f()
