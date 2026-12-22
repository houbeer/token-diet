# The winning submission (#159, "Final A: AdaptiveProjector")

## Identity and provenance

| Item | Value | Evidence |
|---|---|---|
| Archive | `submissions/winning/archive/HAICK_Transformers_final_A_AdaptiveProjector.zip` | byte-identical copy of the file that was uploaded |
| SHA-256 | `ca3a558ef717a1f48fabd0eca9979a2f124181860590697e339cb25ae1048731` | `submissions/winning/SHA256SUMS`; checked by `tests/test_packaging.py` |
| Submission ID | **#159** | author-provided mapping of #159 to this archive (the bot message shows the ID only); the result itself matches the Discord bot screenshot (kept privately) |
| Built by | `claude/final/build.py` in the original project | It took the code of the round-8 Gemini-track solution (`gemini/round8/solution.py`) unchanged and wrote a new `config.yaml`. |
| Built when | final day of the challenge, within about 10 minutes (the session log is timed 06:45–06:53 UTC) | AI-assistant session transcript |

Final A (#159) and Final B (#158) have **byte-identical `solution.py`** files. The round-8
submissions R8_2 (#155) and R8_8 (#156) contain the same code with a different module docstring; their syntax
trees are identical once the docstring is removed. All four differ in `config.yaml`, so the
winning method is fully described by that code and its configuration.

## Official result (Team Transformers, VLM Token Pruning Optimisation Challenge)

| Final leaderboard | Value |
|---|---:|
| Final rank | **1st** |
| Combined final score | **70.21777966577383** |
| Public score | 75.62089106460543 |
| Private score | 67.76115924679537 |
| Custom score | 68.74816798314981 |
| Cost used | 0.23131760344057137 |

| Public split, per setting | Value |
|---|---:|
| Overall accuracy retention A | 88.9% |
| Single-image retention | **93.7%** (highest of all 13 recorded team submissions) |
| Multi-image retention | 100% |
| Multi-turn retention | 68.2% |
| Compute saved (worst setting) | **68.8%** |
| Memory saved | not reported; the official formula implies about 89.5% with no slowness penalty |

**Provenance and cross-check (2026-12-21).** The per-setting values for #155, #156, #158 and #159
were compared with the leaderboard bot's Discord messages in screenshots, and all match (public score,
overall, single-image, multi-image, multi-turn, compute saved; the bot also lists "FLOPs vs full
model", which equals 100 minus compute saved in all four). The final leaderboard screenshot (Token
Diet challenge page, "Private Scores" tab, headed "Official Final Private Leaderboard") shows
Transformers first with raw score 70.2178 (normalised 70.22) and the runner-up at 67.8642, a margin of
2.35. The page shows the challenge's weight in the overall event as 20%, so this is one challenge,
not the whole hackathon. The screenshots are kept privately because they show other participants.

Two things are **not** evidenced by the screenshots. First, the **ID-to-method mapping** is
author-provided: the bot messages show submission IDs only. Second, the full-precision values (75.62089106460543,
67.76115924679537, 68.74816798314981, 70.21777966577383, cost used 0.2313) and the labels "private",
"custom" and "combined" are author-provided text; the page labels 70.2178 as the raw score of its
private leaderboard and does not show the other values.

**Combined-score arithmetic (unresolved).** The team's rules summary states: "The team's top two
public submissions are evaluated on the private split. Final score = 30% public + 70% private."
This is the team's transcription of the rules, not the organizers' text. With the full-precision
values:

| Quantity | Value |
|---|---:|
| 0.3 × 75.62089106460543 + 0.7 × 67.76115924679537 | 70.11907879213840 |
| Reported combined score | 70.21777966577383 |
| Difference | +0.09870087363544 |
| Public weight that would reproduce the total with a linear blend | 0.312558 |

No simple combination of the published numbers reproduces the total: 0.3 × public + 0.7 × custom
gives 70.81, and the mean of public and private gives 71.69. One possible explanation is a score
computed on the pooled public + private data. Because the score is non-linear (accuracy^1.5,
worst-setting savings), it would then not be a weighted mean of the two split scores. That is an
untested hypothesis, and the discrepancy is left unresolved. **Custom score** and **cost used** are
reported without interpretation, because their definitions are not documented here.

## Method in one paragraph

Keep 28–42% of each image's visual tokens right after the projector, chosen for spatial coverage
and local distinctiveness, and never prune inside the language model. Then shrink each layer's KV
cache to a layer-dependent share of the original prompt length, and let that budget grow over
dialogue turns. The full pipeline is in [architecture.md](architecture.md), and the submitted
plain-language description is in
[`submissions/winning/METHOD.md`](../submissions/winning/METHOD.md).

## Configuration

| Parameter | Value | Role |
|---|---|---|
| `adapt_mode` | `proj_adapt` | keep ratio depends on image type (first image of turn 1) |
| `photo_p_keep` / `rich_p_keep` | 0.28 / 0.42 | photo vs text-rich keep ratio |
| `rich_lo` / `rich_hi` | 10.8 / 12.6 | thumbnail mean-norm ramp between the two |
| `multi_p_keep` | 0.35 | later images in multi-image prompts |
| `small_tile_1` / `small_tile_3` | 0.85 / 0.40 | floors for 1-tile and ≤ 3-tile images (first image only) |
| `small_bonus` | 0.08 | extra keep ratio for small images, scaled by 1 − n/1024 |
| `norm_weight` | 0.15 | weight of the token norm in the cell score |
| `*_llm_keep` | 1.0 | **no cut inside the LLM** |
| `mem_frac` | 0.09 | mean KV budget as a share of original prompt length |
| `layer_profile` | 0.25 ×8, 0.8 ×5, 1.9 ×5, 1.35 ×10 | per-layer budget multiplier (normalised to mean 1) |
| `kv_sink`, `kv_recent`, `text_share` | 4, 16, 0.6 | protected entries |
| `image_fair`, `cover_frac` | true, 0.4 | per-image quotas, 40% spread for coverage |
| `w_last`, `w_cum`, `use_true_age` | 1.0, 0.5, true | eviction score: last + 0.5 · cumulative / exposure |
| `linear_growth`, `kv_turn_growth`, `kv_growth_cap` | true, 36, 144 | budget growth on later turns |
| `safe_history_img` | true | treat entries relabelled `history` as image entries if `image_id >= 0`, but only when the runner visibly marks text with negative ids |

A few keys in the archived `config.yaml` (`llm_layer`, `llm_block`, `llm_queries`, `kv_keep`,
`evict_mode`) are shared defaults of the round-8 code. They have no effect when no LLM cut is
made. The clean refactor rejects any configuration with an LLM cut (`NotImplementedError`), so
that it never silently changes behaviour.

## Why this design was chosen on the final day

At the time, the team was 3rd on the public leaderboard with #119 (74.77). Two submission slots
were left for this track, there was no time for a GPU evaluation, and two other final-day packages
(R8_2, R8_8) were already prepared by the Gemini track. The decision rested on one observation from
the project's own history, recomputed in
[`results/local_vs_official.csv`](../results/local_vs_official.csv):

> On the same 80 dev single-image samples, every submission that cut inside the LLM retained
> **7–32 percentage points less** single-image accuracy on the official public split than
> locally. The two projector-only submissions retained **2–4 points more**.

![Local vs official single-image retention](../figures/local_vs_official_single.png)

The conclusion was that local accuracy for projector-only pruning is a conservative estimate, while
local accuracy for in-LLM cuts is not to be trusted. Final A therefore spends its compute budget on
**more visual tokens at the projector** (28–42% instead of 40% + a 45% cut at layer 3) instead
of on an in-LLM cut. It keeps the multi-turn KV design of #119, which had matched local
expectations.

What was known at submission time, and what was not:

* **Not done:** no GPU evaluation of Final A on any split before submission.
* **Done:** a 4-sample real-model CPU check. Final A lost one document answer that the full model
  got right, and Final B did not. In that session the assistant recommended submitting **B
  first**, on that evidence. B was submitted as #158.
* **Estimated:** worst-setting compute saved of about 72% (A) and 73.5% (B), from the analytic
  FLOP model. The official values were lower: 68.8% and 69.6%. The bet was that the accuracy gain
  would outweigh the compute loss compared with #119 (81.2%).

## Final A vs Final B: same code, one configuration difference

Both run the byte-identical `solution.py`. Their configurations differ only in how the
**first image of turn 1** is budgeted:

| Key | Final A (#159) | Final B (#158) | Effect |
|---|---|---|---|
| `adapt_mode` | `proj_adapt` | absent (default `none`) | A takes its first-image budget from the text-richness ramp; B uses `projector_keep` |
| `photo_p_keep` / `rich_p_keep` | 0.28 / 0.42 | – | A: 28% for photos up to 42% for text-rich images |
| `rich_lo` / `rich_hi` | 10.8 / 12.6 | – | thumbnail-norm range of the ramp |
| `projector_keep` | 0.28 (unused by the A path) | **0.30** | B: a flat 30% for every first image |
| `multi_p_keep` / `multi_p_keep_override` | 0.35 / – | – / 0.35 | later images: 35% in both, through different keys |
| `rich_llm_keep`, `photo_llm_keep`, `multi_llm_keep` | 1.0 | – | no LLM cut in either |

Everything else is identical: the cell-coverage selection, the small-image floors (85% for one
tile, 40% for up to three tiles, plus the size bonus), the KV eviction and the turn growth. The
`METHOD.md` files differ only in the sentence that describes the budget.

So A keeps **fewer** tokens than B on photos (28% vs 30%) and **more** on text-rich images (up to
42%). Official public results:

| | Final A | Final B | A − B |
|---|---:|---:|---:|
| Public score | 75.62 | 74.69 | +0.93 |
| Single-image retention | 93.7 | 91.0 | +2.7 |
| Multi-turn retention | 68.2 | 69.9 | −1.7 |
| Compute saved | 68.8 | 69.6 | −0.8 |

The pattern is consistent with the design intent: spending tokens on text-rich images helps
single-image questions, and the extra tokens cost a little compute. It is **not proven**, for
three reasons. Each configuration was evaluated once on a hidden split of about 900 samples, with
no per-task breakdown. The multi-turn difference has no tested explanation; turn-1 budgets apply
in dialogues too. And the 4-sample CPU check before submission pointed the other way.

## Final-day results in context

| Submission | Public | Single | Multi-turn | Compute | Local single (full dev) |
|---|---:|---:|---:|---:|---:|
| #119 R7_1_MTKV (reference) | 74.77 | 83.9 | 71.6 | 81.2 | 88.5 |
| #155 R8_2 SmallTileSafe | **76.85** | 87.5 | 71.5 | 80.4 | 89.0 (team-reported) |
| #156 R8_8 CleanLate14 | 67.15 | 79.9 | 66.8 | 70.3 | 92.6 (team-reported) |
| #158 Final B | 74.69 | 91.0 | 69.9 | 69.6 | not run |
| #159 Final A | 75.62 | **93.7** | 68.2 | 68.8 | not run |

*"Team-reported" local values come from the full-dev GPU runs reported in the final-day session.
Their result files are not in the project.*

What the numbers show, and what they do not:

1. **R8_2 had the highest public score, and Final A had the winning combined score.** R8_2 kept
   #119's layer-3 cut and added small-image protection. It gained 3.6 pp single-image retention
   over #119 at almost the same multi-turn retention and compute. Final A gave up 11.6 pp of
   compute saved compared with R8_2 for 6.2 pp more single-image retention, and scored 1.23 lower
   on public. According to the team's rules summary, the two best public submissions (#155 and
   #159) were scored on the private split. #159's combined score placed first. R8_2's private
   and combined scores were not recorded, so the two cannot be compared on the private split, and
   no reason for the outcome is claimed.
2. **Small-image protection coincided with a single-image gain.** The R8_2 − #119 difference (+3.6
   pp) is consistent with the earlier finding that small images lose counting and detail under a
   layer-3 cut ([failure_analysis.md](failure_analysis.md#3-hidden-task-weaknesses)). There is no
   official per-task breakdown, so the cause is not established.
3. **Another in-LLM cut transferred badly.** R8_8's single late cut at layer 14 went from 92.6%
   (team-reported full dev) to 79.9% officially, the largest drop of the final day. R8_2's layer-3
   cut dropped 1.5 pp, and #119's 4.6 pp. This fits the earlier pattern of local over-prediction
   for cuts inside the LLM. As before, the mechanism is not established.
4. **The projector-only arms had the highest single-image retention of any submission** (93.7% and
   91.0%; the previous best was Grid40's 92.9%). They also saved the least compute of the final
   day, and their multi-turn retention was below #119's.
5. **The compute estimate was optimistic.** The analytic estimate on final day (about 72% / 73.5%)
   was 3–4 pp above the official worst-setting values. The worst setting was not identified.

The private score of #159 (67.76) was well below its public score (75.62). No private per-setting
breakdown is available to explain the gap.

## How do we know the refactor is the same method?

| Check | Result | Where |
|---|---|---|
| Synthetic equivalence: same inputs into the archive and the refactor, for the A and B configs | identical outputs on > 5,000 hook calls (projector, LLM layer and eviction) | `tests/test_equivalence.py` |
| Mutation check: change one of five parameters in the refactor | each change detected by the equivalence test | run manually during development; see [reproducibility.md](reproducibility.md) |
| Real model, CPU fp32, 2 dev samples (7-tile photo, 1-tile image) | identical predictions (`Male`, `5`, both equal to the full model), FLOPs, KV bytes and kept tokens (501 / 1,792 and 217 / 256) | outputs not included |

This is evidence, not proof. The archive remains the reference implementation.

## Limitations of the official results

* **No GPU evaluation of Final A before submission.** It was chosen from historical transfer
  patterns and a 4-sample CPU check.
* **One official evaluation per submission.** Differences of 1–3 points between final-day
  submissions may be within noise. The public split has about 900 samples, and no confidence
  intervals are available.
* **The final-day explanations are hypotheses.** Why Final A beat Final B on single images, and
  why its combined score ranked first, were not tested.
* **Provenance.** The final-day per-setting results and the final rank match screenshots that are
  kept privately. The ID-to-method mapping is author-provided.
