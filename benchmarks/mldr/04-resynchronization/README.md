# MLDR Phase 4 · When do downstream groups recover?

**A stable boundary stopped propagation, whether its flag came from text or a persistent ID.** Across all 202,775 interior deletions on the eligible MLDR training corpus, Content-Anchored recovered a nonempty suffix of original groups in 71.35% of cases at 4,096 tokens. Hashing persistent IDs yielded 70.95–71.07% across three fixed seeds. Keeping the original text-derived boundaries at their former ordinal positions yielded 1.71%.

**The value of text hashing depends on what the index can rely on.** It reconstructs boundaries from the current chunk texts without a stored mask or persistent IDs for boundary placement. Our update benchmark supplies persistent IDs, making the ID alternatives strong controls. Neither the structural census nor the synthetic edits establish a retrieval-quality advantage.

![Measured example of a boundary moving with the same content](example.svg)

The example is the first sampled source with 9–18 chunks and an interior anchor leaving room to display four or more protected chunks. It illustrates an early insertion. The table below covers every sampled edit.

## 1. What recovered, and where it failed

A recovery requires a nonempty tail of identical **whole groups** with the same retained IDs, tokens and order. We measure the number of downstream chunks up to its first group. If grouping never recovers, capped distance runs to the end. Empty suffixes are excluded from rates. A terminal anchor protects no downstream chunks. A shared cut can occur earlier than the next anchor, for example when the capacity rule happens to coincide.

| Cap | Recovered before end | Rate | Median capped distance | p95 | Maximum |
|:---|---:|---:|---:|---:|---:|
| 1,024 | 153,334 | 75.62% | 4 | 14 | 50 |
| 2,048 | 147,949 | 72.96% | 4 | 15 | 54 |
| 4,096 | 144,682 | 71.35% | 4 | 16 | 54 |

The three rows reuse the same independent deletions across 8,606 training sources. Each position is counted once per cap. The primary analysis at 4,096 gives each deletion equal weight. Averaging the within-document rates gives 62.02% for Content-Anchored, 61.59–61.73% for ID hashing and 1.66% for position replay. Longer documents offer more opportunities for a protected tail.

- **An unchanged anchor with a following chunk.** All 143,042 such deletions recovered by the next anchor at every cap. This includes all 18,094 cases where the deleted chunk itself was an anchor and a later nonterminal anchor survived. The guarantee follows from deterministic packing restarting after a retained anchor, given unchanged downstream tokens, cap and prefix.
- **No later anchor.** Only 1,506 of 52,292 deletions recovered before the end at 4,096. Another 7,441 cases had a terminal anchor only, with 134 early recoveries. Across both strata 58,093 deletions reached the end. In 789 completely anchor-free documents only 286 of 7,951 deletions recovered.
- **Worst observed case.** Removing chunk 3 in source 4570 affected group alignment over 54 downstream chunks spanning 7,199 tokens at 4,096. A hard cap limits one input's size. It gives no comparable bound on propagation.

[All deletion controls](tables/deletion_controls.csv) · [Census and subgroups](tables/census.csv) · [Tail distribution](tables/census_distribution.csv)

## 2. Measured GPU updates

We sampled 60 development sources by a deterministic hash. Their 1,342 native chunks stayed intact. Each policy received the same 720 edits, equally divided among equal-length replacement, length-changing replacement, insertion and deletion. Every edit started from the original cache at one of three interior positions. Deletion removed original text. Insertions used a new ID and donor text absent from the document.

| Policy | Recovered / 720 | Tokens/edit | Writes/edit | Calls/edit | Downstream reach | Mean ms |
|:---|---:|---:|---:|---:|---:|---:|
| Content-Anchored | 328 | 1,499.8 | 9.52 | 1.035 | 4.38 | 43.58 |
| Initial content bit pinned to ID | 341 | 1,469.4 | 9.35 | 1.017 | 4.21 | 42.30 |
| Initial content bit replayed by position | 181 | 1,953.2 | 12.45 | 1.163 | 7.32 | 59.63 |
| ID hash, seed 0 | 364 | 1,262.7 | 7.89 | 1.006 | 3.48 | 34.06 |
| Ordinal hash, seed 0 | 199 | 1,787.5 | 11.31 | 1.150 | 6.91 | 52.77 |

Reach is the farthest actually rewritten downstream ID in chunk positions. The GPU sample includes late edits at the penultimate chunk in one third of cases. Its edit distribution differs from the exhaustive deletion census. Of 320 edits with an observable next content anchor, all 320 recovered by that anchor. Content-Anchored rewrote **0 of 4,416** protected vector occurrences and replay rewrote **2,204**. The mean distance to recovery in that stratum was 5.22 chunks, or 802 native tokens. In only 8 of the remaining 400 cases did a complete tail survive.

### Comparisons with identical initial layouts

The first three rows start with identical groups and embedding hashes. The last two form another exact pair. All differences below subtract the second policy from the first. Intervals are exploratory 95% paired source bootstraps with 10,000 draws, seed 0. Each source keeps its positions and repeated measurements together.

| Comparison | Scope | Δ refreshed tokens [95% CI] | Δ T4 ms [95% CI] |
|:---|:---|---:|---:|
| Content vs replay | All | −453.4 [−573.6, −338.2] | −16.04 [−20.23, −11.91] |
| Content vs replay | Insertions and deletions | −967.7 [−1,194.8, −753.6] | −34.90 [−42.72, −27.41] |
| Content vs replay | Both replacements | +60.8 [+10.8, +135.8] | +2.82 [+0.86, +5.59] |
| Content vs pinned ID | Insertions and deletions | 0.0 [0.0, 0.0] | −0.02 [−0.18, +0.13] |
| Content vs pinned ID | Both replacements | +60.8 [+10.8, +135.8] | +2.60 [+0.66, +5.33] |
| ID hash vs ordinal hash | All | −524.7 [−638.8, −416.5] | −18.71 [−22.44, −15.08] |

Compared with replay, Content-Anchored saved 36.9% of refreshed tokens for insertion and 42.4% for removal of original chunks. It cost 4.3% more for equal-length replacement and 4.1% more for variable-length replacement. Pinned ID agreed with Content-Anchored on every insertion and deletion by construction. Retaining the original bit on replacement avoided anchor churn in this workload. ID hashing and ordinal hashing had identical footprints on replacement. On deletion alone, when no new ID was needed, stable ID hashing saved 47.8% of tokens against ordinal hashing.

[All operations and strata](tables/updates.csv) · [Source-paired contrasts](tables/contrasts.csv)

## 3. How strong is the ID baseline?

In the 60-document sample, seed 0 ID hashing used shorter inputs than Content-Anchored. Mean lengths were 894 versus 973 tokens, with target-token-weighted lengths of 1,524 versus 1,770. Its observed speed is therefore conditional on that layout and device. Offline accounting over seeds 0, 1 and 2 gave an average of 1,316.6 refreshed tokens per edit for ID hashing versus 1,499.8 for content, a paired difference of +183.2 tokens for content [27.3, 346.9]. The two additional seeds had no GPU timing or quality runs.

Across all 8,606 sources, initial mean inputs were much closer, 925–929 tokens for those ID seeds and 923 for content. The corresponding token-weighted means were 1,630–1,636 and 1,623. Their similar recovery rates support stability of the boundary under positional shifts as the main mechanism. These observations do not prove equivalence or overall superiority of either strategy. Future evaluation should compare original and audited post-edit retrieval quality against persistent-ID hashing, including cases where stable IDs are unavailable or regenerated.

[Seed sensitivity](tables/seeds.csv) · [Seed comparisons](tables/seed_contrasts.csv)

## 4. Prior evidence, local regrouping and integrity

- **Phase 3 reanalysis.** Of 300 earlier insertions at 4,096, 100 were at the end. Among the other 200, content recovered in 126, replay in 4 and fixed-count groups in 0. Of 124 cases with an observable downstream anchor, 3 recovered earlier and 121 exactly at the anchor. Those older removals undid insertions. The earlier and current data stay separate. [Archived-history analysis](tables/archive.csv)
- **Local planner prototype.** Splicing the original suffix at the first safe common boundary reproduced every complete grouping in 608,325 deletion and cap combinations and all 720 new content updates. At 4,096 the deletion planning loop examined 10.79 chunks per edit on average, 65.6% fewer than a full scan. This excludes preparing metadata and constructing the output. GPU timings use the original full planner. Its measured regrouping averaged 0.55 ms of 43.58 ms, so the scan reduction has limited headroom for end-to-end latency here. [Scan counts](tables/repair.csv)
- **Verification.** The T4 checked 3,600 body updates and 300 no-ops over 7,800 timed trials. Every incremental output agreed with a fresh build. Maximum absolute component error was 2.38 × 10⁻⁷. All no-ops required zero encoder calls. Independent checks reconstructed group boundaries, token inputs, physical calls, writes and removals. [Verification](checks/060.json)
- **Limits.** This is an exploratory mechanism study with synthetic changes on training documents. No fresh test evaluation, edited qrels or nDCG measurements were introduced. The original non-inferiority question remains open. [experiment guide](../README.md)
