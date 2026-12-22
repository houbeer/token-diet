# Research journey

The project ran in eight rounds over the challenge, in three parallel tracks named after the AI
coding assistant each was developed with (Claude, Codex, Gemini). The tracks shared code and
results. All three were directed by the same team member; the assistant names are kept because the
original project folders use them and the provenance of every archive depends on them.

`experiments/registry.csv` has one row per candidate (39 rows) with parent, source location,
settings, local evidence and official result. This page tells the story; the registry holds the details.

## Lineage of the official submissions

```mermaid
flowchart TD
    G40["#26 v1 Grid40<br/>59.71"] --> Q8
    PR["#25 v1 Progressive<br/>62.32"] --> Q8
    DV1["#30 DivKV v1<br/>64.60"] --> Q8["#53 DivKV v2 q8<br/>73.31"]
    Q8 --> R3A["#63 r3a<br/>74.64"]
    R3A --> R4C["#73 r4c<br/>74.61"]
    R4C --> FL["#91 Folio Line<br/>72.22"]
    R4C --> G7["#106 G7<br/>66.47"]
    R3A --> MTKV["#119 R7_1_MTKV<br/>74.77"]
    MTKV --> R82["#155 R8_2<br/>76.85 (highest public)"]
    MTKV --> R88["#156 R8_8<br/>67.15"]
    MTKV --> FA["#159 Final A<br/>75.62 public · 1st in final ranking"]
    MTKV --> FB["#158 Final B<br/>74.69"]
    G40 -. "projector selection" .-> FA
    G40 -. "projector selection" .-> FB
```

Public scores are shown. Only #159 has private and combined final values.

## Family A: classical projector pruning (round 1)

* **Grid40** (#26, Codex track). Each image is split into 4 × 4-token cells. Tokens are scored by
  contrast to their cell, distinctiveness and norm, 1–2 tokens per cell are reserved, and 40% are
  kept. It had the **best single-image retention of any submission (92.9%)** but no cache eviction,
  so memory saved was only about 57.5% and the score was 59.71.
* **DivKV v1** (#30, Claude track). Greedy max-min cosine diversity at 25% keep, in the spirit of
  DivPrune, plus heavy-hitter + recent cache eviction at 35%. Memory saturated (about 90%) but accuracy
  dropped (single 81.3%): 64.60.
* **Lesson:** both axes are needed. Grid40's selection and DivKV's eviction were combined in round 2.

## Family B: progressive pruning inside the LLM (rounds 1–5)

* **Progressive** (#25): Grid40 plus a second cut at LLM layer 4 (62.32).
* **DivKV v2 q8** (#53): Grid40 40% at the projector, then 45% of image tokens kept at layer 3,
  chosen by the attention of the last 32 prompt tokens. The KV budget was tied to the *original*
  prompt length (`mem_frac` 0.095). Score **73.31**, the first large step.
* Codex variants of the layer-3 selection at a matched budget (Detail/Region/Focus, Anchor/Relay/
  Trace/Weave, Line/Reserve/Row) did not beat it. On a 320-sample holdout, r4c scored 84.3% single
  against 77.9–78.9% for Anchor and Relay.

## Family F: KV-cache eviction (rounds 2–3)

* **r3a** (#63, 74.64). Eviction budgets follow a per-layer profile: small in layers 0–7 and large
  in layers 13–17. The profile was chosen in an eviction lab on 8 train dialogues, where it raised the
  turn-1 mark from 0.704 to 0.783 at equal memory. r3a stayed the control arm for the rest of the
  project.

## Family E: multi-image fairness (round 4)

* **r4b** gives each image a fair share of the cache. It gained +0.016 multi-turn mark on a held-out
  set (95% interval 0.005–0.027).
* **r4c** (#73, 74.61) is r4b plus Codex's *Span40* question-span queries. Span40 gained on dev
  (mostly charts) but **regressed on both independent splits**: val documents and a 320-sample holdout.
  Officially, r4c tied r3a. This was the first clear sign of dev overfitting.

## Family C: adaptive routing (round 5)

The idea: documents and charts need many more tokens than photos, so route images by a cheap
text-richness signal (the mean norm of the thumbnail tile's projector features) and spend the
budget where it matters.

* **r5a / c5a:** text-rich images keep 70%, with the cut deferred into the LLM. In a CPU lab on 24
  train documents they scored 22.1 marks against 14.7 for r4c (13 wins, 0 losses).
* **Folio, Guard, Delay, Axes, Bridge, Thread, Depth** (round 5C, Codex) explored where to defer
  the cut and how hard to cut photos to pay for it.
* **Folio Line** (#91) routed images with norm < 13.0 to a cut at layer 0 (70%) and layer 14 (20%),
  and cut photos to 25% at layer 3. It was the **best local arm** (dev 75.12, holdout 82.60), but scored
  **72.22** officially. See the postmortem in [failure_analysis.md](failure_analysis.md#1-folio-line-91).

## Family D: learned token scoring (round 6)

* A 2-layer MLP scorer (1029 → 64 → 1, 65,985 parameters) was trained with a ListNet loss to
  predict which visual tokens later layers attend to. The target was the attention of layers 12–23:
  0.55 · future-token attention + 0.45 · last-query attention. It used 600 train samples.
* Out-of-fold, the scorer **captured 76.4% of the target attention mass at 40% keep**.
* Answer accuracy did not follow. On the untouched holdout, the learned layer-1 scorer (G3, 86.9%)
  was *below* the heuristic G7 (88.7%) that used the same cut schedule, and it was also below on full dev
  (91.2% vs 93.6%). Capturing attention is not the same as preserving the answer.
  ![Learned vs heuristic](../figures/learned_vs_heuristic.png)
* **G7** (#106), the best heuristic arm of the round (routed L1 60% + L13 about 24%), scored **66.47**
  officially, 8.17 points below r3a despite being ahead on every local split. Postmortem in
  [failure_analysis.md](failure_analysis.md#2-g7-106).

## Family G: the "safe contract" (rounds 7–8 and the final)

After two routed submissions had failed officially, round 7 restricted candidates to a contract that
had always transferred: **at most one cut inside the LLM, never at layer 0 or 1**. It also fixed the
multi-turn weaknesses found in the round-6 audit.

* **R7_1_MTKV** (#119, 74.77): r3a plus multi-turn KV. The budget grows linearly across turns
  (36 per turn, capped at 144), uses true token age, has fair per-image quotas with 40% coverage, and
  guards against `image_id = 0` for text. It was the best on `val_locked` (73.0 vs r3a 72.32) and became the
  team's best public score until the last day.
* Other round-7 arms (small-tile floors, an edge-aware projector, single late cuts at L12/L14, a
  continuous projector adaptation) traded single-image accuracy against multi-turn accuracy or compute,
  and none beat MTKV on `val_locked`.
* **Round 8 / final day.** Four submissions went in on the last day. Their official values match the
  leaderboard bot's Discord messages (checked against screenshots kept privately; the ID-to-method mapping is
  author-provided):
  * **#155 R8_2 SmallTileSafe**: MTKV plus small-image protection (1-tile images keep 85%, up to 3
    tiles keep 58%, and no layer-3 cut when a single-image prompt has fewer than 220 visual tokens left). Public **76.85**, the
    **team's highest public score** (single 87.5, multi-turn 71.5, compute 80.4).
  * **#156 R8_8 CleanLate14**: one late cut at layer 14 for single images. Public 67.15 (single 79.9,
    compute 70.3). Its single-image retention fell 12.7 pp below its team-reported full-dev value.
  * **#158 Final B UniformProjector**: projector only, flat 30%. Public 74.69 (single 91.0, compute 69.6).
  * **#159 Final A AdaptiveProjector**: projector only, 28–42% by text-richness. Public 75.62
    (single **93.7**, compute 68.8). **1st in the final ranking** with a combined score of 70.2178.
* Final A kept MTKV's cache design and removed the in-LLM cut entirely, moving the budget to the
  projector with Grid40-style selection and photo/text-rich routing. See
  [winning_solution.md](winning_solution.md) for the A-vs-B configuration difference and a
  discussion of the final-day results that does not claim causes.

![Final day](../figures/final_day.png)

## Dialogue turns: what eviction and in-LLM cuts cost

![Dialogue turns](../figures/dialogue_turns.png)

On the 55 official val dialogues, turning eviction off raised the projector-only multi-turn mark at
every turn. Without eviction, the L3 cut was below projector-only at every turn. Both mechanisms cost
later-turn accuracy, and the final design kept only the one that the score rewards most: memory
savings, weighted 0.6.
