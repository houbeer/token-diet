# Token Diet: Efficient Vision-Language Inference via Adaptive Token Pruning

**1st place, HAICK 2026 VLM Token Pruning Optimisation Challenge (Team Transformers).**
A training-free inference policy that makes a frozen InternVL3.5-1B vision-language model
cheaper to run. It drops most visual tokens before the language model and compresses the
KV cache layer by layer, while keeping the model's answers.

| Winning submission #159 (official) | |
|---|---:|
| **Final rank** | **1st** |
| Combined final score | **70.2178** |
| Single-image accuracy retained (vs the full model) | **93.7%** |
| Compute saved (worst setting) | **68.8%** |
| Multi-image / multi-turn accuracy retained | 100% / 68.2% |
| Public / private score | 75.62 / 67.76 |

*The combined score is 2.35 points above the runner-up (67.86). Single-image retention of 93.7% is the highest
of all 13 recorded team submissions.*

## What I built

* **Projector-side token selection.** Each image's visual tokens are scored by local contrast,
  distinctiveness and norm, with guaranteed spatial coverage. The keep ratio adapts from 28%
  (photos) to 42% (text-rich images) using a one-number text-richness signal.
* **Layer-profiled, multi-turn KV-cache eviction.** Each layer keeps about 9% of the prompt on
  average, with attention sinks, recent tokens and text protected and fair per-image quotas. The
  budget grows over dialogue turns.
* **An evidence-driven decision.** Across 8 rounds, local evaluation over-predicted every method
  that pruned *inside* the LLM. The winning design moved all pruning to before the LLM.
* **Reproducible packaging.** The exact submitted artifact (SHA-256), a refactor tested for
  equivalence against it, 60 CPU tests in CI, and figures regenerated from CSVs.

## Architecture

```mermaid
flowchart LR
    IMG["Image(s)<br/>1-7 tiles each"] --> ENC["Vision encoder<br/>(frozen)"] --> PROJ["Projector<br/>256 tokens / tile"]
    PROJ --> SEL{{"First image: keep 28-42%<br/>ratio set by text-richness<br/>cell coverage + distinctiveness"}}
    PROJ --> LATER{{"Later images: keep 35%<br/>same selector"}}
    SMALL["Small-image protection<br/>1 tile keeps at least 85%<br/>up to 3 tiles at least 40%<br/>plus a size bonus"] -.-> SEL
    SEL --> LLM["Qwen3 LLM, 28 layers<br/>(frozen, no cut inside)"]
    LATER --> LLM
    Q["Question + own<br/>earlier answers"] --> LLM
    LLM <--> KV[("KV cache")]
    KV --> EV{{"Evict to ~9% of prompt length<br/>layer profile · sinks · recent · text<br/>fair image quotas · grows per turn"}}
    EV --> KV
```

Details: [architecture](docs/architecture.md) · [winning solution](docs/winning_solution.md)

## Final-day results

![Final-day results](figures/final_day.png)

| Submission | Design | Public score | Single | Multi-turn | Compute saved |
|---|---|---:|---:|---:|---:|
| #119 R7_1_MTKV (previous best) | cut at LLM layer 3 + multi-turn KV | 74.77 | 83.9 | 71.6 | 81.2 |
| #155 R8_2 SmallTileSafe | #119 + protection for small images | **76.85** | 87.5 | 71.5 | 80.4 |
| #156 R8_8 CleanLate14 | single late cut at LLM layer 14 | 67.15 | 79.9 | 66.8 | 70.3 |
| #158 Final B UniformProjector | projector only, flat 30% | 74.69 | 91.0 | 69.9 | 69.6 |
| **#159 Final A AdaptiveProjector** | **projector only, adaptive 28-42%** | 75.62 | **93.7** | 68.2 | 68.8 |

*Official public split; accuracy columns are retention (%) of the full model. Multi-image
retention was 100% for all five.*

**#155 R8_2 achieved the team's highest public score (76.85). #159 Final A achieved the winning
combined final score (70.2178, 1st place).** The two made opposite trade-offs: R8_2 kept a cut
inside the LLM and saved more compute, while Final A spent compute on visual tokens and retained
the most single-image accuracy. R8_2's private and combined scores were not recorded, so the
repository does not explain why Final A's combined score ranked first
([analysis](docs/winning_solution.md#final-day-results-in-context)).

## The key observation behind the design

![Local vs official](figures/local_vs_official_single.png)

On the same 80 dev samples, every submission that cut inside the LLM retained **7–32 points less**
single-image accuracy on the official split than locally. Two of the best local arms were among
the worst official ones. Projector-only submissions retained slightly more than locally. The
final-day results fit this pattern: the late-cut R8_8 fell from 92.6% in a team-reported full-dev run to 79.9%
officially. They do not prove its cause ([methodology](docs/methodology.md),
[failure analysis](docs/failure_analysis.md)).

## Research journey

Eight rounds, seven families of ideas ([history](docs/experiment_history.md),
[registry of 39 candidates](experiments/registry.csv)):

| Family | Idea | Best official public score |
|---|---|---:|
| A · Projector pruning | cell-coverage selection (Grid40), max-min diversity (DivPrune-style) | 64.60 |
| B · In-LLM pruning | attention-based cut at layer 3 (FastV-style) | 73.31 |
| F · KV eviction | heavy hitters + sinks + recent, per-layer budget profile | 74.64 |
| E · Multi-image fairness | per-image cache quotas | 74.61 |
| C · Adaptive routing | send text-rich images to a deferred, gentler cut | 72.22 |
| D · Learned scoring | 66k-parameter MLP trained to predict later-layer attention | not submitted |
| G · Safe contract | at most one in-LLM cut (R8_2), then none at all (Final A) | **76.85** public / **1st** final |

![All official submissions](figures/official_submissions.png)

## What failed, and what it taught

* **Folio Line (#91)**: best locally, 2.4 points below the control (#63) officially. The
  worst-setting rule charged it for single-image dialogues, which the dev split did not contain.
  A team-run measurement on such dialogues predicted its official compute within 0.8 pp.
* **G7 (#106)**: ahead of the control on every local split, 9.2 pp behind it officially on single
  images. The cause is **not established**. The leading hypothesis (a runner position-convention
  issue) was formed after the fact and is contradicted by one lab
  ([graded evidence](docs/failure_analysis.md#2-g7-106)).
* **CountBench**: arms with a layer-3 cut kept 20% of the full model's counting marks, hidden inside
  an aggregate that barely moved.
* **Learned scoring**: a scorer that captured 76% of future attention did not beat the heuristic on
  held-out answers.

## Reproducibility

Checked on 2026-12-21 (Python 3.12, CPU; also in a fresh clone):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
cd submissions/winning && sha256sum -c SHA256SUMS && cd ../..   # exact winning archive is intact
pytest                                                          # 60 tests: unit, synthetic equivalence, packaging
pip install -e ".[figures]" && python scripts/make_figures.py   # regenerate all figures from results/
```

Exact artifact: `submissions/winning/archive/HAICK_Transformers_final_A_AdaptiveProjector.zip`, SHA-256
`ca3a558ef717a1f48fabd0eca9979a2f124181860590697e339cb25ae1048731`. What the tests do and do not show:
[reproducibility](docs/reproducibility.md).

## Repository layout

```
submissions/winning/   exact #159 archive + extracted files + SHA256SUMS (source of truth)
submissions/history/   the 12 other official submissions with recorded results
src/token_diet/        readable refactor: pruning/, routing/, cache/, scoring/, solution.py
tests/                 CPU tests (no model, no data needed)
evaluation/            local hook-emulating harness and analysis (needs competition files)
results/               every number used here, as CSV, with sources
figures/               generated from results/ by scripts/make_figures.py
configs/               winning config, Final B config, unevaluated ablations
docs/                  architecture, method, methodology, history, failures, related work
experiments/           registry of all 39 candidates
```

## Limitations

* **Single model, single competition.** All results are for InternVL3.5-1B under this challenge's
  scoring and data. Nothing here shows that the design generalises.
* **The official runner is a black box.** Explanations of its behaviour are inferences.
* **Combined-score formula not documented.** The reported combined score is not exactly
  reproduced by the 30% public / 70% private blend. The arithmetic and its status are in
  [winning solution](docs/winning_solution.md#official-result-team-transformers-vlm-token-pruning-optimisation-challenge).
* **Evidence-equivalent, not proven equivalent.** The refactor matches the archive on over 5,000
  synthetic hook calls and two real-model samples. The archive remains the reference.
* Competition data, labels, model weights and the organizers' scripts are not included.

## Attribution

Developed by **Beradai Houssameddine Diaelhak** as part of Team Transformers, working with AI coding assistants
(Anthropic's Claude, OpenAI's Codex and Google's Gemini). The `claude`, `codex` and `gemini` track
names refer to the assistant each line of work was developed with.

Thanks to:

* the **HAICK 2026 organizers** for the challenge, data, scoring and leaderboard,;
* the **InternVL** and **Qwen** teams for the open model;
* the authors of H2O, StreamingLLM, FastV, DivPrune and the other work discussed in
  [related work](docs/research_review.md);
* the authors of DocVQA, ChartQA and CountBench.

## License

MIT for the code, documentation and results written for this project ([LICENSE](LICENSE)). The
model, the competition material and all cited works belong to their owners and are not included
or relicensed. See [publication status](docs/publication_status.md) for what has and has not been
cleared for publication.
