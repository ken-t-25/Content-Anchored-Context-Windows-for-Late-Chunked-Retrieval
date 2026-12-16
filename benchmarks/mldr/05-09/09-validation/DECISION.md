# Phase 9 · A useful combination with credible alternatives

The 104 all-version-eligible papers from Phase 8 contributed 208 successive updates. We used the current project planners for Long Late and Local Contextual and reconstructed group policies from frozen tokens and flags. Across 7,604 target occurrences, 4,992 were unique exact token matches on both sides. Of these, 3,731 remained in place and 1,261 shifted. The remaining 2,612 targets are new, changed or ambiguous. No matching filter was applied to total work.

## Which surviving units retained their full context?

| Grouping | Shifted | Same position | Mean context | Tokens for both updates | Text minus policy, paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Text anchors | 24.43% | 52.40% | 1,401 | 6,073 | — |
| Token anchors | 25.69% | 52.18% | 1,405 | 6,039 | +34 [−172,237] |
| Length hash | 31.56% | 58.57% | 1,154 | 5,817 | +256 [83,431] |
| Fixed 8 | 1.27% | 59.61% | 977 | 6,115 | −42 [−262,172] |
| Ordinal hash | 1.06% | 55.37% | 1,362 | 6,278 | −205 [−422,−7] |
| Exact carry | 24.11% | 53.42% | 1,351 | 6,068 | +4 [−142,143] |
| Replay v1 positions | 0.63% | 55.16% | 1,443 | 6,248 | −175 [−361,−8] |
| Long Late 4096/512 | 1.03% | 23.77% | 3,236 | 7,869 | −1,797 [−2,203,−1,418] |
| Local 1024, one neighbor | 55.67% | 81.53% | 376 | 13,378 | −7,306 [−8,373,−6,259] |
| Local 4096, one neighbor | 55.59% | 81.29% | 385 | 13,683 | −7,610 [−8,700,−6,550] |
| Independent | 100% | 100% | 141 | 3,751 | +2,322 [1,979,2,667] |
| Full | 1.03% | 19.51% | 4,185 | 7,538 | −1,465 [−1,915,−1,060] |

A retained context has exactly the same encoder input and target span. Percentages pool survivors, while work averages the two-transition sum per paper. Independent preserves no neighbor context. Local protects shifted units well but encodes many overlapping windows. Long Late supplies substantially more context. No quality ordering follows.

Text preserved 308 of the 1,261 shifted targets. For the 67 papers contributing any shifted targets, the equal-paper comparison is smaller than the pooled gap. Text minus ordinal is +10.70 percentage points [5.62,16.32]. Text minus carry is −1.36 [−4.73,1.74] and text minus token anchors is −0.08 [−5.21,4.98]. Among nonmoving survivors, text minus ordinal is −2.98 [−6.56,0.74] points. Gains concentrate in shifted material. An unchanged position can be sufficient when the text around it is stable.

The simple length rule beat text on refreshed count for all three seeds. Its contexts were shorter (1,108–1,206 mean tokens by seed). The token hash control kept nearly identical mean context and work to text hashing. Neither was evaluated for new retrieval quality. A content-derived key can also implement exactly the same rule as text hashing. There is no credible exclusivity result.

## What changed on the T4?

All 104 papers, the same versions, three methods and seed 0 for seeded arms. Grouping flags and alias plans were computed offline. GPU timing covers the project's warm incremental application of the plans, including grouping, inference and writes. It excludes tokenization, flag generation, alias matching, independent verification, archive work and downstream index maintenance. Each logical update was timed twice from the same warm predecessor, with methods shuffled by source. The following sums each paper's two sequential updates before averaging.

| Rule | Tokens | GPU calls | Warm time | Version 3 vectors with any coordinate change above 1e−5 |
|---|---:|---:|---:|---:|
| Text | 6,072.75 | 2.788 | 201.70 ms | 0 / 3,941 |
| Exact carry | 6,085.71 | 2.760 | 200.31 ms | 1,047 / 3,941 |
| Ordinal | 6,323.17 | 2.913 | 203.82 ms | 0 / 3,941 |

Single-seed CUDA work can differ from the three-seed means. All three wrote 73.12 raw-key vectors per paper over the two steps, as each version introduced new storage keys. No meaningful wall-clock separation is established. Across 936 transitions and 312 no-ops, all incremental matrices passed their same-layout rebuild checks. Maximum absolute error was 3.43e−7. No-ops triggered zero encoder calls and writes. All 1,248 exact work predictions agreed with the GPU trace.

Carry changed the final layout on 46 papers at seed 0. All 1,047 changed addresses also changed a coordinate above 1e−5, while none of the 2,894 identical carry addresses did. The affected subset had mean cosine 0.98453 and median 0.99678 between routes. Of all final targets, 359 fell below 0.99 and 94 below 0.95. These are descriptive thresholds. The cumulative effects on a search ranking are unknown. Text and ordinal had identical final addresses on all papers and only floating-point noise in vectors.

**An extreme illustration, selected by lowest cosine.** On paper `1603.08866`, the first paragraph in version 3 was assigned alias `v2-0` through version 2 and `v3-0` on the direct route. This changed the first cut. Zero-based paragraph 1 was encoded by itself on the sequential path and alongside paragraph 0 on the direct path. Its cosine was 0.77469. Text included paragraphs 0–7 on both routes, while ordinal used 0–1 on both. Even the two different carry layouts each matched a fresh rebuild using its own aliases within 1.35e−7. This distinguishes genuine policy history from an incremental implementation error.

**Stop decision.** The useful finding is a reproducible final contextual index without retaining grouping aliases, together with some reuse under displacement. Token anchors, coarse length rules and other controls preclude claiming a unique advantage of the exact text hash. Stop at the five-phase limit.

[Structural means](means.csv) · [Source-paired intervals](paired.csv) · [CUDA work](cuda_cost.csv) · [Cosines](cosine.csv)
