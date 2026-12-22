# Runner compatibility

The organizers evaluated submissions with their own runner, which calls the hooks
described in [architecture.md](architecture.md). Its source was never published, so local results depend on how
closely a local emulation matches it. This page lists what is known, what was only inferred, and
how the final design avoids the open questions.

## Known from documentation or exact agreement

| Behaviour | Status | Basis |
|---|---|---|
| Prompt construction and FLOP accounting | matches exactly | 0.0 FLOP difference on 637 / 637 dev single-image samples against the organizers' reference cache |
| Multi-turn history holds the solution's own answers; grading is teacher-forced on the full model's answer | documented | organizers' prompt and scoring scripts |
| Encoder FLOPs are counted | matches | same reference cache |

## Inferred from official numbers (not proven)

These inferences come from official compute values that would have been impossible under the
alternative behaviour. They are strong, but they are not code-level confirmation.

| Behaviour | Inference |
|---|---|
| `select("projector")` is called once per image, with all tiles concatenated | Folio Line's single-image branch fired, and the compute it reached matches it |
| `select("llm_layer_0")` and `("llm_layer_1")` are called | Folio Line and G7 reached their expected compute savings; Folio Line's plan is only built at layer 0 |
| `turn_id` is 1-based | Folio Line's `turn == 1` routing fired |

## Open questions that mattered

| Question | Candidate conventions tested locally | Affects |
|---|---|---|
| Position ids after an in-LLM `Keep` | `keep` (original positions), `compact0` (renumber before layer 0), `repack_all` (renumber after every cut), `H1a` (second cut overwrites indices) | any in-LLM cut |
| Position of the first generated token after an in-LLM cut | prompt length, layer-0 length (`short`), last-layer length (`H1e`) | any in-LLM cut |
| `image_id` of text tokens in `cache_info` | `-1`, `None`, `0` (`H3`) | eviction that reads `image_id` |
| Image entries from earlier turns | kept as `image`, or relabelled `history` | multi-turn eviction |

Results of the local compatibility labs (round 6, 52 samples, and round 7; raw reports not
included), in short:

* Arms with **no in-LLM cut** cannot be affected by the position questions.
* r3a and R7_1_MTKV (one cut at layer 3) were insensitive to `H1b`, `H3` and `history_relabel` in round 7.
* Arms with **two in-LLM cuts** were sensitive to at least one convention in every lab, but to
  different ones in different labs ([failure_analysis.md](failure_analysis.md#2-g7-106)).

## How the final design removes the dependence

* **No in-LLM cut.** Every layer sees the same contiguous sequence, so no position convention
  applies.
* **Guarded `image_id`.** Image ids on `history` entries are trusted only if the runner visibly marks text
  with negative ids (`safe_history_img`).
* **No per-sample state assumptions.** State is reset on turn 1 and updated in `on_new_turn`.
  The equivalence test reuses one instance across all scenarios, because the official runner is
  believed to reuse it (not documented).
* **Defensive fallbacks.** Missing or oddly typed fields fall back to defaults. An exception in the
  projector hook keeps all tokens. An exception in `evict` falls back to a simple recency eviction
  with the same budget, and if that also fails, to keeping the cache unchanged.
