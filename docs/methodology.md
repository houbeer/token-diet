# Evaluation methodology

## The official score

The organizers' scorer (`evaluate_dev.py`, not redistributed) computes, per submission,

```
score = 100 · A^1.5 · (0.4 · Pc + 0.6 · Pm) · (1 − penalty)

A  = 0.50 · A_single + 0.25 · A_multi_image + 0.25 · A_multi_turn      each A_s = min(1, marks_solution / marks_full_model)
Pc = min(1, part(c, 0.40) / 0.90)      Pm = min(1, part(m, 0.50) / 0.90)
part(s, t) = s if s ≥ t else s² / t
```

* `c` and `m` are the compute and KV-memory savings of the **worst** setting (single-image,
  multi-image, multi-turn), taken separately.
* `penalty` applies when the hooks slow the run down.
* Multi-turn turns are graded as `exp(−KL / 0.3)`. The KL is between the solution's and the full
  model's next-token distributions, teacher-forced on the full model's answer. The dialogue history
  contains the solution's **own** earlier answers.
* According to the team's transcription of the rules, the team's top two public submissions were
  evaluated on the private split, and final score = 30% public + 70% private. The reported
  combined score of #159 does not match that formula exactly
  ([winning_solution.md](winning_solution.md#official-result-team-transformers-vlm-token-pruning-optimisation-challenge)).

[`src/token_diet/scoring/competition.py`](../src/token_diet/scoring/competition.py)
re-implements these formulas for analysis. Its tests check that the published per-setting values of every
recorded submission imply a memory saving between 0 and 90% with no penalty: 89.4–90.0% for
the submissions that evicted cache entries, 57.5% for #26 and 68.9% for #25.

Three properties of this formula shaped the whole project:

1. **Accuracy is raised to 1.5**, so one point of accuracy is worth more than one point of
   savings near the operating point.
2. **Savings saturate at 90%** (the `/0.9` cap), so memory beyond about 90% saved earns nothing.
   Every evicting submission sat at about 89.5–90% memory.
3. **Worst-setting savings**: a method that is cheap on single images but expensive on
   dialogues is scored at its dialogue cost. This is how Folio Line (#91) lost compute
   ([failure_analysis.md](failure_analysis.md)).

## Data splits and what each one is good for

| Split | Size | Labels | Used for | Limitation |
|---|---|---|---|---|
| `dev` | 637 single-image, 20 multi-image, 4 dialogues (13 turns) | yes, plus a full-model reference cache | development, the main local report | All 4 dialogues are multi-image. It has the only ChartQA and CountBench samples. It was inspected repeatedly. |
| `train` | large; a 150-sample *screen* and a 300-sample *holdout* were drawn from it | yes | candidate screening, scorer training (600 samples) | No ChartQA and no CountBench at all |
| `val` | 194 single-image, 55 dialogues | yes | the locked validation set of round 7 (`val_locked`) | No ChartQA and no CountBench |
| Official public | hidden | no | leaderboard during the challenge | Composition unknown. One score per submission. |
| Official private | hidden | no | 70% of the final ranking | Seen only once, at the end |

The local harness emulates the hooks with the frozen HuggingFace model and grades with the
official `evaluate_dev.py`. Its FLOP count matched the organizers' reference cache exactly
(0.0 difference on 637/637 dev single-image samples; the same is checked analytically in
`tests/test_scoring.py`). **Accuracy did not transfer as well**: see below.

## How comparable are the numbers in this repository?

Every row in `results/` carries a `split` or `source` column. Numbers from different rows should
only be compared when they come from the same split and the same history convention.

| Label used in the README | Meaning |
|---|---|
| *official public* | the organizers' leaderboard value |
| *official private / total* | final leaderboard values, available for #159 only |
| *local dev (full)* | the official scorer on all 661 dev samples, own-answer history, 2× T4 GPU |
| *local common80* | the 80 dev single-image samples that every early run shared |
| *R6 screen / holdout* | 150 / 300 train samples (the screen was used for selection, the holdout was not) |
| *R7 val_locked* | the official val split, frozen before round-7 candidates were scored |
| *analytic* | computed from a configuration with the FLOP model, not measured |

## Known weaknesses of the methodology

These are stated plainly because they explain most of the project's surprises.

1. **Local accuracy was a biased predictor for in-LLM cuts.** On identical dev samples, local
   single-image retention exceeded the official value by 7–32 points for every in-LLM cut, but
   fell short of it for projector-only methods (`results/local_vs_official.csv`). On full dev, the
   final-day in-LLM arms continued the pattern (R8_2 −1.5 pp, R8_8 −12.7 pp, team-reported local
   values). The cause is not established. The candidates are differences in runner position handling, task mix and hardware
   precision ([runner_compatibility.md](runner_compatibility.md)).
2. **The local ranking inverted on the public split.** Folio Line and G7 were the best two arms on
   local dev and the worst two officially (`figures/rank_inversion.png`).
3. **The dev dialogues are not representative.** There were 4 dialogues, all multi-image, while
   the official val dialogues are 54.5% single-image. A local multi-turn "gain" of +10 points for
   Folio Line came mostly from one dev dialogue.
4. **Aggregate accuracy hid a collapse.** CountBench retention was 20% (3 of 15 full-model marks)
   for every L3-cut arm, hidden inside the exact-match aggregate by lucky yes/no flips. Neither
   train nor val contains CountBench or ChartQA, so no held-out set could catch it.
5. **Repeated looks at dev.** The 62 ChartQA samples were examined across several rounds with no
   independent chart set. Any chart-specific tuning is therefore at risk of overfitting.
6. **Small official signal.** Each submission gives one public number per setting. Differences of
   a few tenths of a point (e.g. #63 74.64 vs #73 74.61) are within noise.
7. **The final submission was not evaluated on GPU.** Final A was chosen from historical
   transfer patterns and a 4-sample CPU check ([winning_solution.md](winning_solution.md)).
   That check favoured Final B, which officially scored lower.

## Statistical practice used in later rounds

From round 6 on, the harness reported paired differences against a fixed control (r3a) on the same
samples, with 95% paired intervals and win/loss counts. Candidates were selected on the screen
split and then judged on an untouched holdout or on `val_locked`. This removed several false
leads (e.g. Span40 and the learned scorer), but it could not remove the transfer bias above,
because that bias came from the evaluation environment and not from sampling.
