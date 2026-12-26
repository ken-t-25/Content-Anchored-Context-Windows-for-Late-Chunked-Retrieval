# MLDR Phase 2 · exact incremental updates

**Content-Anchored cut refresh work nearly in half against the frozen Long Late baseline.** Across 900 matched body edits, it refreshed 49.3% fewer input tokens and rewrote 49.4% fewer vectors. Mean warm latency on the Colab T4 fell from 74.82 to 30.66 ms. All seven methods matched their own rebuilds within tolerance.

**The quality criterion remains open.** On the original corpus, [Phase 1](../01-retrieval/README.md) measured an nDCG@10 difference of +0.00190 for Content-Anchored minus Long Late, with a source-paired 95% interval of [−0.02333, +0.02807]. The proposal requires a lower bound above −0.02. Both had Recall@10 of 0.95. Synthetic edits can invalidate the original judgments, so Phase 2 evaluates update cost and numerical correctness only.

![Average cost per body edit and original quality for the seven frozen policies](costs.svg)

## What the same 900 edits cost

The study covered all 100 MLDR test documents and 1,536 native chunks, with zero exclusions. Each document contributed three separate histories, starting at its first, middle and last chunk. Each history replaced one chunk at equal token length, inserted the original text under a new ID immediately afterwards, then deleted that new ID. Deletion reverses the insertion and leaves the replacement in place. Stable IDs make it possible to track each retained vector. The same 100 sources contributed the 100 original queries and positive qrels.

Costs below are per body edit except for the total number of physical model calls. The timer starts with a warm document cache. Each observation averages two trials from that same cache. Each method also removed 300 vectors, counted separately from writes. Prefix-only and no-op controls are excluded from this table.

| Frozen policy | Original nDCG@10 | Original Recall@10 | Input tokens | Writes | Calls total | Mean ms | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Independent | 0.74065 | 0.92 | 98.54 | 0.67 | 600 | 4.00 | 5.00 | 7.35 |
| Independent + Prefix | 0.63600 | 0.93 | 486.76 | 2.26 | 641 | 11.30 | 6.16 | 64.64 |
| Full Late | 0.75270 | 0.95 | 2,391.14 | 15.69 | 900 | 77.93 | 64.79 | 174.05 |
| Long Late | 0.75270 | 0.95 | 2,337.78 | 15.16 | 935 | 74.82 | 63.14 | 165.22 |
| Local Contextual | 0.74141 | 0.93 | 939.16 | 2.22 | 900 | 18.69 | 17.96 | 31.77 |
| Sticky ID Groups | 0.75270 | 0.95 | 2,276.33 | 14.92 | 913 | 72.64 | 62.15 | 160.19 |
| **Content-Anchored** | **0.75460** | **0.95** | **1,185.78** | **7.68** | **888** | **30.66** | **20.94** | **87.89** |

The primary configuration uses 4,096 tokens for Long Late (512 overlap), Sticky and Content-Anchored (k = 8, no prefix). Local Contextual uses the selected 1,024-token cap and one neighbor per side. Full Late encodes only the edited document. Independent needs no new embedding when the inserted ID is removed. It has the lowest mean cost. Independent, Local Contextual and Content-Anchored form the [descriptive frontier](tables/quality_cost.csv) for original nDCG versus either tokens or mean latency. This ranking uses point estimates.

### Paired comparison with Long Late

| Metric per edit | Anchored minus Long Late | Paired 95% interval | Saving | Lower / same / higher cost |
|---|---:|---:|---:|---:|
| Refreshed input tokens | −1,152.00 | [−1,329.95, −976.96] | 49.28% | 708 / 163 / 29 |
| Rewritten vectors | −7.48 | [−8.69, −6.29] | 49.36% | 703 / 187 / 10 |
| Physical calls | −0.0522 | [−0.0811, −0.0267] | 5.03% | 53 / 841 / 6 |
| Warm latency, ms | −44.16 | [−52.18, −36.42] | 59.03% | 829 / 0 / 71 |

Each of 10,000 paired bootstrap draws resamples 100 sources with replacement, keeping each source’s nine edits together (seed 0). All four intervals lie below zero. The totals were 1,067,204 versus 2,104,006 tokens and 6,909 versus 13,644 writes. The two methods tied on calls for 841 edits. A single call can process very different sequence lengths.

Mean regrouping and invalidation took 0.38 versus 0.28 ms, cache lookup and encoding took 28.61 versus 69.97 ms, and pooling and in-memory writes took 1.66 versus 4.56 ms. These measurements omit initial indexing, edit construction, rebuild checks and persistent storage. The intervals reflect variation across sources on one VM with fixed execution order. Independent hardware repeats would be needed to quantify run-to-run variability.

## Where the savings came from

| Matched cap | Overlap | Sources over cap | Tokens per edit, anchored / positional | Token saving | Writes saved | Mean ms, anchored / positional |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 128 | 91 | 821.51 / 1,482.07 | 44.57% | 40.75% | 19.11 / 34.25 |
| 2,048 | 256 | 54 | 1,076.06 / 1,940.59 | 44.55% | 41.75% | 27.47 / 56.61 |
| 4,096 | 512 | 7 | 1,185.78 / 2,337.78 | 49.28% | 49.36% | 30.66 / 74.82 |

**Resynchronization was directly observable.** In 372 edits across 74 documents, at least one retained chunk followed the next unchanged downstream anchor. We counted the same 3,207 vector occurrences across those edits for every method. Content-Anchored rewrote zero of them at every cap. At 4,096, Long Late rewrote 3,197, Sticky 3,128 and Full Late 3,207. Independent and Local Contextual also rewrote zero. For the 124 qualifying insertions, Long Late rewrote all 1,069 downstream vectors at every cap. Equal-length replacement behaved differently at 1,024, where Long Late rewrote only 215 of 1,069. The 528 remaining edits had no such suffix to test. [Matched suffix counts](tables/suffix_comparison.csv)

**Anchor-free documents show a limitation.** The 17 sources with no original anchors saved 5.1% of tokens against Long Late at 4,096, compared with 55.0% on the 83 with anchors. Replacement removed an anchor 46 times and created one 27 times among 300 targets. Middle edits were most expensive for Content-Anchored at 1,479 tokens on average, compared with 1,171 early and 907 late. These overlapping [subgroups](tables/subgroups.csv) differ in length and structure.

**Context length also matters.** The initial mean input lengths were 793 tokens for Content-Anchored and 2,223 for Long Late. Weighting context by the number of target tokens yields 1,360 and 2,776. Only seven sources exceeded the 4,096-token limit. The observed saving combines shorter groups with boundary stability. This comparison cannot isolate the causal effect of anchoring at equal realized context length.

**Sticky is competitive with a smaller cap.** At 1,024, Sticky averaged 752.39 tokens and 17.60 ms versus 821.51 and 19.11 ms for Content-Anchored. At 2,048 and 4,096, Content-Anchored used 27.8% and 47.9% fewer tokens than Sticky. Sticky retains a history-dependent partition. After undoing the insert, its map differed from greedy packing in 149, 93 and 14 of 300 histories at the three ascending caps. [Structure and drift](tables/structure.csv)

## Correctness and limitations

- **Rebuild agreement.** Four frozen profiles use 15 distinct settings. The Colab run checked 31,500 updates, including controls, over 63,000 timed trials. Replays matched exactly. The maximum absolute difference against a policy-specific rebuild was 3.05 × 10⁻⁷ (absolute tolerance 10⁻⁶, relative tolerance 10⁻⁵). Sticky rebuilds used the stored map. All 13,500 no-ops made zero encoder calls, refreshed zero tokens and wrote or removed zero vectors.
- **Sticky split and merge.** The ordinary histories yielded 182 / 106 / 15 splits and 2 / 3 / 0 adjacent merges at ascending caps. Removing an empty group was counted separately. A [targeted GPU check](mldr-phase2-sticky-merge.json) forced a genuine adjacent merge at each cap, restored the original map, retained all untouched downstream vectors and verified the final no-op. These extra cases are outside the averages.
- **Shared prefix.** The corpus has no titles. Independent + Prefix uses up to 64 lead tokens. Each of 300 simulated shared-prefix changes invalidated all dependent vectors, totaling 4,608 writes, 1,004,244 tokens and 423 calls. The six settings without a shared prefix needed zero calls. This control is separate from the body workload.
- **Runtime.** A CUDA allocation warning occurred during source 62. That source passed all checks. Excluding it from both sides gives 30.12 versus 74.32 ms, a 59.5% reduction. The full sample remains primary. [Timing check](tables/timing_sensitivity.csv)
- **Integrity.** The final archive matches the Colab SHA-256 and reproduces both partial checkpoints byte for byte at the document level. The offline audit reconstructed token spans, cache changes, writes, removals and actual batches, including 86 updates with additional physical calls. It verified the recorded numerical checks without rerunning inference. Future work on retrieval after edits requires audited labels.

[experiment guide](../README.md) · [Verification](tables/verification.json) · [Summary metrics](tables/metrics.csv) · [Paired intervals for every baseline](tables/bootstrap.csv)
