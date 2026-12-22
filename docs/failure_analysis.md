# Failure analysis

Two submissions that were the best arms locally scored among the worst officially, and an
aggregate metric hid a task-level collapse. This page explains what is known about each case and
how strong the evidence is.

Evidence is graded throughout:

| Tier | Meaning |
|---|---|
| **Confirmed** | an official number, a file hash, or a computation anyone can repeat from `results/` |
| **Demonstrated locally** | reproduced in a local experiment, which may not reflect the organizers' runner |
| **Plausible** | consistent with the evidence, but not tested in a way that could have refuted it |
| **Unverified assumption** | a belief about the organizers' runner, whose source was never published |

![Rank inversion](../figures/rank_inversion.png)

---

## 1. Folio Line (#91)

**Design.** Text-rich images (thumbnail norm < 13.0) skipped projector pruning and were cut
inside the LLM: 70% kept at layer 0, then 20% of those at layer 14. Photos were cut to 25% at
layer 3 (r3a used 45%) to pay for it. It was the best arm locally: full dev 75.12 vs r3a
68.20, holdout 82.60 vs 76.10.

**Official outcome.** Public score 72.22 vs r3a 74.64. Single +2.3 pp, multi-turn −5.4 pp,
compute saved −6.4 pp (81.2% → 74.8%).

| Finding | Tier | Evidence |
|---|---|---|
| The compute loss comes from **single-image dialogues**, which dev did not contain. All 4 dev dialogues show several images, while 54.5% of val and train dialogues show one image. On 12 single-image + 12 multi-image dialogues, the Codex runner measured 74.0% combined compute saved for Folio Line (59.4% on single-image dialogues) and 81.1% for r3a. The official values are 74.8% and 81.2%. | **Confirmed** (quantitative prediction within 0.8 pp, made from team data) | `gemini/ROUND6_AUDIT.md`, Codex dialogue run |
| The local multi-turn gain (+10 pp on dev) was mostly **one dialogue**: 80% of the gain came from `multi_turn-dev-00002`, where deferring an image changed the turn-1 answer. | **Confirmed** (from the dev run files) | same |
| Cutting **photos to 25%** lost accuracy. On 147 holdout photos Folio Line scored 85 marks vs r3a 93. | **Demonstrated locally** | R6 holdout, `results/local_gpu_runs.csv` |
| **Routing was too broad.** 43% of dev singles were routed. 154 of those 275 were exact-match or multiple-choice questions, and together they gained one mark at a high compute cost. Nearly all gains came from images with norm ≤ 11. | **Demonstrated locally** | round-6 band decomposition |
| Layer 0 was the first in-LLM cut ever submitted. If the runner renumbered positions after it (`compact0`) or set the next decode position from the layer-0 length (`short`), the single-image gain would shrink. | **Plausible / unverified assumption** | Lab, 52 samples: Folio Line single retention 87.3% (`keep`) → 81.3% (`compact0`) → 36.6% (`short`). The official 86.1% is **inconsistent with `short`**, which collapsed the arm in the lab. |

**What it taught.** The worst-setting rule punished a method that was cheap on the sampled
settings but expensive on an unsampled one. A dev split with only multi-image dialogues could
not reveal this.

---

## 2. G7 (#106)

**Design.** The same routing idea, with an earlier first cut that left layer 0 intact. Text-rich
images (norm < 12.2) kept 60% at layer 1, chosen with r3a's cell score, and about 24% at layer
13. Photos followed r3a exactly.

**Official outcome.** Public score 66.47, single-image retention **74.6% vs r3a 83.8%**
(−9.2 pp), although G7 was ahead of r3a on every local split: full dev 93.6% vs 88.3%,
holdout 88.7% vs 77.9%. Folio Line, on the same hidden split, was at 86.1%.

The team's investigation (`gemini/round7/ROOT_CAUSE_INVESTIGATION.md`, written during the
challenge) ranked a runner position-convention bug as the primary cause. Its findings are
re-graded here, more conservatively.

### Confirmed

* The archive (SHA-256 `f7235285…`) is the archive in `submissions/history/106_gemini_g7`.
  The team recorded it as byte-identical to the evaluated source and configuration.
* The official values imply **no slowness penalty** and about 89.7% memory saved, the same
  level as r3a. The loss is in accuracy, not in efficiency.
* The public compute saved (75.8%) is below r3a's (81.2%). This is consistent with the routed
  branch running, since a G7 that never routed would have cost what r3a costs.
* **CountBench cannot explain the G7–r3a gap.** Both scored 3 of 15 full-model marks on dev
  CountBench, so this weakness is shared.
* Across every task stratum observed locally (DocVQA, ChartQA, exact match, MCQ, scene OCR),
  G7 − r3a was ≥ 0 on dev and on the holdout.

### Demonstrated locally

* **Position-convention lab, 6 documents, CPU.** Three hand-written runner variants were
  tested: H1a, where the second cut overwrites instead of composing indices; H1b, which repacks
  positions after each cut; and H1e, where the decode position follows the last layer's length.
  Under them, G7 fell from 6.00 marks to 3.57, 3.87 and 1.73. Folio Line kept more of its lead
  (5.57, 4.31, 3.86), and r3a, with a single cut, moved less (3.69 under `keep`; 3.69, 3.81, 2.81). Under H1a and H1e this
  reproduces the official ordering, Folio Line > r3a > G7.
* **Compatibility lab, 52 samples, GPU.** Under `compact0`, `short` and `history_relabel`,
  G7's result was **identical** to `keep`. Only `repack_all` hurt it, and `repack_all` hurt
  r3a just as much (32.4 → 11.3). r3a's official result matched local expectations, so
  `repack_all` is very unlikely to be the official convention.
* A G7-only code path, `history_img_safe`, misclassifies every cache entry as an image if the
  runner marks text with `image_id = 0`. In the 6-document lab this cost 0.11 of 6 marks: real, but
  small.

### Plausible

* **A runner convention that harms two composed in-LLM cuts** (H1a-like) would explain why both
  two-cut submissions under-delivered and why G7 (L1 + L13) was hit harder than Folio Line
  (L0 + L14). It is the best available explanation.
* An **unobserved task type** on the public split, where the L1 cut fails, could also contribute.
  The argument that "no reweighting of non-negative strata gives −9.2 pp" only covers strata
  that appear in dev or train.

### Unverified assumptions

* Which position convention the official runner uses after one or several `llm_layer_k` cuts,
  and which position the first generated token gets.
* The sentinel value of `cache_info.image_id` for text tokens.
* Whether image entries from earlier turns are relabelled `history`.

### Critique of the original investigation

The investigation is careful and was useful, but its wording is stronger than its evidence:

1. **The hypotheses were formed after the result was known.** H1a, H1b and H1e were written
   to explain an observed ordering, and the conventions that did not reproduce it were not
   given equal weight. Reproducing an ordering on 6 documents with one of several candidate
   conventions is weak confirmation.
2. **"Mathematically proves"** appears where the argument is a consistency check. For example,
   75.8% compute saved is consistent with the routed branch running. It does not prove which
   cuts ran, or at what ratios.
3. **"5 of 5 one-cut submissions transferred, 2 of 2 two-cut submissions failed" is confounded.**
   The two failures were also the only routed submissions, the only ones with deferred
   projector pruning, and the only ones that saved less compute. With seven data points, the
   number of cuts cannot be separated from these factors.
4. **The compatibility lab partly contradicts the primary hypothesis.** G7 was robust to every
   standard convention tested in round 6. Only the custom conventions written in round 7
   reproduce the failure.

**Status:** the cause of G7's official loss is **not established**. The decision taken from it
still held: never cut at layers 0–1, and use at most one in-LLM cut. The final submission went
further and used none.

---

## 3. Hidden task weaknesses

![Task retention](../figures/task_retention_heatmap.png)

* **CountBench.** On dev, the full model earned 15 of 29 marks. r3a and MTKV kept 3 (20%), and a
  late cut at layer 14 kept 13 (87%). Eleven of the 29 CountBench images are single-tile, which
  leaves only about 53 visual tokens after a projector cut plus a layer-3 cut. Repeated identical
  objects are also penalised by a distinctiveness score. **Confirmed** on dev. The loss was
  hidden in the exact-match aggregate by gains on yes/no questions. Train and val contain no
  CountBench (and no ChartQA), so no held-out split could detect it.
* **Final A's response:** a 1-tile image keeps at least 85% of its tokens, a ≤ 3-tile image at
  least 40%, and there is no layer-3 cut. **Final A's CountBench retention was never measured.**
* **DocVQA and ChartQA** were the other weak strata for L3-cut arms (39–57% retention on dev).
  This motivated the text-rich keep ratio of 0.42.
* **Multi-image at 100% gave false confidence.** 19 of the 20 dev multi-image tasks are coarse
  multiple-choice comparisons. Official multi-image retention was 100% for almost every
  submission, so it said nothing about fine detail.

### Multi-turn drift is partly not a pruning problem

The official rule puts the solution's **own** earlier answers into the history. In round-4 runs
on multi-image dialogues, later turns scored about 0.84–0.86 with the full model's answers in the
history but only about 0.68 with the method's own answers. The first answer differed from the
full model's in 60 of 64 dialogues (`claude/experiments/ROUND5.md`). Part of the multi-turn loss
is therefore inherited from turn 1, and no cache policy on later turns can recover it.

---

## 4. Final day: R8_8 (#156)

**Design.** #119's cache policy, a wider projector budget (46%), and a single late cut at layer 14
(33% kept) for single images. Multi-image prompts kept #119's layer-3 cut.

**Outcome.** Public 67.15, the lowest final-day score. Single-image retention was 79.9% officially
against 92.6% in the team-reported full-dev run (−12.7 pp), and compute saved was 70.3%.

| Finding | Tier |
|---|---|
| Single-image retention fell much further from local to official than for R8_2 (−1.5 pp) or #119 (−4.6 pp) | **Confirmed** for the official values. The local values are team-reported, and their files are not in the project. |
| A late cut is expensive: compute saved was 70.3% vs 80.4% for R8_2 | **Confirmed** (official) |
| A runner convention for in-LLM cuts, or a task-mix difference, caused the drop | **Plausible**, untested. It is the same open question as for G7. |

R8_8 is one more data point for the pattern that local evaluation over-predicted cuts inside the
LLM. It does not identify the cause.

---

## 5. Methodology weaknesses

The detailed list is in [methodology.md](methodology.md#known-weaknesses-of-the-methodology). In
short: local accuracy for in-LLM cuts was biased upwards, dev dialogues were unrepresentative,
aggregate metrics hid task collapses, dev was inspected repeatedly, and the final submission was
chosen without a GPU evaluation. The project learned to report task strata, use paired intervals
against a fixed control, and lock a validation split. The biggest lesson was to prefer designs whose
behaviour does not depend on unpublished runner details.
