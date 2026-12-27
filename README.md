# Token Diet

**Makes a vision-language model cheaper to run, without training it again.** 1st place in the HAICK 2026 VLM Token Pruning Optimisation Challenge (Team Transformers).

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/token-diet-phone-dark.svg">
  <source media="(max-width: 600px)" srcset="assets/token-diet-phone-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/token-diet-dark.svg">
  <img src="assets/token-diet-light.svg" width="100%" alt="Token Diet, 1st place at HAICK 2026. 68.8% less compute, 93.7% of single-image accuracy kept. An X-ray drawing keeps 28% of its squares and a blood test keeps 42%.">
</picture>

<sub>Illustration: the same selection rule, run on the pixels of two sample images. The real one works on the model's own tokens.</sub>

A vision-language model cuts every image into hundreds of visual tokens and reads them all. Most of them add little. Token Diet does two things to a frozen InternVL3.5-1B:

1. **Before the language model**, it keeps only 28 to 42% of the visual tokens. Every region of the image stays covered, and images with text keep more.
2. **While the model answers**, it shrinks the KV cache layer by layer to about 9% of the prompt, and lets it grow as the conversation continues.

## Results

Official result of the winning submission, #159. Accuracy is the share of the full model's accuracy that is kept.

| | Token Diet |
|---|---:|
| **Final rank** | **1st**, 70.22 points (runner-up: 67.86) |
| **Compute saved**, worst setting | **68.8%** |
| Accuracy kept, one image | **93.7%** |
| Accuracy kept, several images | 100% |
| Accuracy kept, long conversations | 68.2% |

Long conversations are the weak spot: almost a third of the accuracy is lost there. The combined score is explained in [the winning solution](docs/winning_solution.md).

## Try it

No GPU, model or competition data needed. Python 3.10 or newer.

```bash
git clone https://github.com/houbeer/token-diet && cd token-diet
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest
```

You should see 60 tests pass, in about 40 seconds on a CPU. They run the selection and the cache policy on synthetic data, and check that the readable code in `src/` gives the same results as the submitted archive.

```bash
# Check that the winning archive is intact
cd submissions/winning && sha256sum -c SHA256SUMS && cd ../..

# Draw every figure again from results/
pip install -e ".[figures]" && python scripts/make_figures.py
```

Running it on the real model needs the model weights and the competition files, which are not included. See [reproducibility](docs/reproducibility.md).

## How it works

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

Each image token is scored by how much it differs from its neighbours and from the whole image, plus a little for its size. The two best tokens of every small region are always kept. One number, measured on the thumbnail, tells text-rich images from photos and sets the budget.

More: [architecture](docs/architecture.md), [winning solution](docs/winning_solution.md)

## The idea that won

![Single-image accuracy of each submission, locally and officially](figures/local_vs_official_single.png)

Our local tests were too optimistic about every method that removed tokens *inside* the language model. On the official data, those submissions kept **7 to 32 points less** single-image accuracy than on our 80 local samples. Methods that removed tokens *before* it held up. So for the final day I moved all token removal to before the language model, and that submission won.

This fits the pattern but does not prove the cause: [methodology](docs/methodology.md), [failure analysis](docs/failure_analysis.md).

## Go deeper

<details>
<summary><b>The final day: five submissions compared</b></summary>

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

</details>

<details>
<summary><b>Eight rounds, seven families of ideas</b></summary>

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

</details>

<details>
<summary><b>What failed, and what it taught</b></summary>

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

</details>

<details>
<summary><b>Repository layout</b></summary>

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

</details>

## Limits

* **Single model, single competition.** All results are for InternVL3.5-1B under this challenge's
  scoring and data. Nothing here shows that the design generalises.
* **The official runner is a black box.** Explanations of its behaviour are inferences.
* **Combined-score formula not documented.** The reported combined score is not exactly
  reproduced by the 30% public / 70% private blend. The arithmetic and its status are in
  [winning solution](docs/winning_solution.md#official-result-team-transformers-vlm-token-pruning-optimisation-challenge).
* **Evidence-equivalent, not proven equivalent.** The refactor matches the archive on over 5,000
  synthetic hook calls and two real-model samples. The archive remains the reference.
* Competition data, labels, model weights and the organizers' scripts are not included.

## Credits

Developed by **Beradai Houssameddine Diaelhak** as part of Team Transformers, working with AI coding assistants
(Anthropic's Claude, OpenAI's Codex and Google's Gemini). The `claude`, `codex` and `gemini` track
names refer to the assistant each line of work was developed with.

Thanks to:

* the **HAICK 2026 organizers** for the challenge, data, scoring and leaderboard;
* the **InternVL** and **Qwen** teams for the open model;
* the authors of H2O, StreamingLLM, FastV, DivPrune and the other work discussed in
  [related work](docs/research_review.md);
* the authors of DocVQA, ChartQA and CountBench.

## License

MIT for the code, documentation and results written for this project ([LICENSE](LICENSE)). The
model, the competition material and all cited works belong to their owners and are not included
or relicensed. See [publication status](docs/publication_status.md) for what has and has not been
cleared for publication.
