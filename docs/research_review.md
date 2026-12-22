# Related work

Every reference below was checked against its arXiv abstract page or proceedings entry on
2026-12-21. A review written during the challenge contained at least one wrong arXiv identifier,
so nothing from it was carried over without re-checking.

For each work, the **Relation** column says honestly how it connects to this project:

* **Used**: the idea was implemented in at least one submitted or evaluated candidate.
* **Shared motivation**: the work addresses the same problem, but the method here was not derived
  from it.
* **Context**: background (model, dataset or mechanism).

## Visual token reduction

| Work | Idea | Relation |
|---|---|---|
| **FastV**: Chen et al., *An Image is Worth 1/2 Tokens After Layer 2*, ECCV 2024. [arXiv:2403.06764](https://arxiv.org/abs/2403.06764) | Image tokens receive little attention after the first layers; drop the least-attended half after layer *K*. | **Used** in family B (#25, #53, #63, #73, #119), which cut image tokens at layer 3 or 4 by attention from prompt tokens. **Not used** in the winning submission, which has no in-LLM cut. |
| **SparseVLM**: Zhang et al., ICML 2025. [arXiv:2410.04417](https://arxiv.org/abs/2410.04417) | Training-free, text-guided, layer-wise sparsification with recycling of pruned tokens. | **Shared motivation.** Question-guided selection (Span40 in #73) and layer-wise cuts follow the same intuition; token recycling was not implemented. |
| **VisionZip**: Yang et al., CVPR 2025. [arXiv:2412.04467](https://arxiv.org/abs/2412.04467) | Select a few dominant visual tokens before the LLM and merge the rest into context tokens. | **Shared motivation.** The final design also reduces tokens only before the LLM, but selects by cell coverage and does not merge. |
| **PyramidDrop**: Xing et al., CVPR 2025. [arXiv:2410.17247](https://arxiv.org/abs/2410.17247) | Visual redundancy grows with depth; drop tokens in stages to form a pyramid. | **Shared motivation** for the multi-stage cuts of Folio Line and G7. Those two-cut designs were the ones that failed officially. |
| **DivPrune**: Alvar et al., CVPR 2025. [arXiv:2503.02175](https://arxiv.org/abs/2503.02175) | Visual token pruning as a max-min diversity problem. | **Used** in #30 (DivKV v1, greedy max-min cosine diversity at 25%). It was replaced by Grid40 cell coverage, which transferred better. The final score's distinctiveness term keeps a weaker form of the idea. |
| **ToMe**: Bolya et al., *Token Merging: Your ViT But Faster*, ICLR 2023. [arXiv:2210.09461](https://arxiv.org/abs/2210.09461) | Merge similar tokens instead of dropping them. | **Shared motivation**: a merge variant (Merge30) was built in round 1 and not submitted. |
| **Worse than Random?**: Wang et al., *When Token Pruning is Worse than Random: Understanding Visual Token Information in VLLMs*. [arXiv:2512.07580](https://arxiv.org/abs/2512.07580) | In deep decoder layers, training-free pruning stops beating random pruning. The depth at which visual information vanishes depends on the task (deeper for OCR). | **Context.** It is consistent with two findings here: attention capture did not predict answer accuracy, and OCR-heavy tasks suffered most from early cuts. Not used. |

## KV-cache compression

| Work | Idea | Relation |
|---|---|---|
| **H2O**: Zhang et al., NeurIPS 2023. [arXiv:2306.14048](https://arxiv.org/abs/2306.14048) | Keep heavy hitters (high cumulative attention) plus recent tokens. | **Used.** This is the base of every eviction policy here, from the template baseline and #30 to the final score `last + 0.5 · cumulative / exposure`. The exposure normalisation (dividing by how long an entry has been visible) was added because raw cumulative attention favours old entries. |
| **StreamingLLM**: Xiao et al., *Efficient Streaming Language Models with Attention Sinks*, ICLR 2024. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453) | The first tokens act as attention sinks; keep them along with a recent window. | **Used**: 4 sink tokens and 16 recent tokens are always kept. |
| **SnapKV**: Li et al., NeurIPS 2024. [arXiv:2404.14469](https://arxiv.org/abs/2404.14469) | An observation window at the end of the prompt predicts which entries later decoding needs. | **Shared motivation.** #53 chose layer-3 survivors by the attention of the last 32 prompt tokens, and eviction weights the latest query's attention. Per-head selection and pooling were not implemented. |
| **PyramidKV**: Cai et al. [arXiv:2406.02069](https://arxiv.org/abs/2406.02069) | Give lower layers larger KV budgets and higher layers smaller ones (pyramidal information funneling). | **Shared motivation, opposite finding for this model.** r3a introduced per-layer budgets, but the profile chosen empirically is small in layers 0–7 and largest in layers 13–17. Treat this as a single-model, single-task observation. |

## Model, position encoding and data

| Work | Relation |
|---|---|
| **InternVL3.5**: Wang et al. [arXiv:2508.18265](https://arxiv.org/abs/2508.18265) | **Context**: the base model family (InternVL3.5-1B was used). |
| **Qwen3 Technical Report**: Yang et al. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) | **Context**: the language model inside InternVL3.5-1B. The identifier was confirmed through consistent citations; the abstract page itself was not retrieved. |
| **RoFormer / RoPE**: Su et al. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) | **Context.** Rotary position embeddings make attention depend on position differences. This is why renumbering positions after an in-LLM cut changes the model's behaviour ([runner_compatibility.md](runner_compatibility.md)). |
| **ListNet**: Cao et al., *Learning to Rank: From Pairwise Approach to Listwise Approach*, ICML 2007. [DOI 10.1145/1273496.1273513](https://doi.org/10.1145/1273496.1273513) | **Used**: the loss of the learned token scorer in round 6. |
| **CountBench**: Paiss et al., *Teaching CLIP to Count to Ten*, ICCV 2023. [arXiv:2302.12066](https://arxiv.org/abs/2302.12066) | **Context**: the source of the counting questions where every L3-cut arm collapsed. |
| **DocVQA**: Mathew et al., WACV 2021. [arXiv:2007.00398](https://arxiv.org/abs/2007.00398) | **Context**: document questions, graded with ANLS. |
| **ChartQA**: Masry et al., Findings of ACL 2022. [arXiv:2203.10244](https://arxiv.org/abs/2203.10244) | **Context**: chart questions, graded with relaxed accuracy. |

## What this project adds to the picture

This is a competition report, not a peer-reviewed study, and it covers a single 1B model. With
that caveat, the main observations relevant to the literature are:

1. **The evaluation environment can reverse rankings.** Method papers usually evaluate in their own
   harness. Here, the in-LLM cuts that looked best in a faithful-looking local harness transferred
   worst to the organizers' runner. Projector-only reduction transferred conservatively.
2. **Attention capture is a poor proxy for answer accuracy.** A scorer that captured 76% of the
   future attention mass did not beat a hand-written heuristic on held-out answers.
3. **Aggregate benchmarks hide collapses.** Counting accuracy fell to 20% of the full model while the
   aggregate barely moved.
