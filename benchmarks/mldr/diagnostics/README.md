# MLDR Development ranking diagnostics

**Interim analysis.** This snapshot predates the [completed 27-configuration sweep](../development/README.md). Thirteen settings had saved rankings at the time. Two others had summary statistics only.

Independent ranked the officially labeled chunk better than Full Late on the archived development queries. Its nDCG@10 advantage was **+0.027432** (paired 95% CI **[+0.021700, +0.033325]**). Full Late retrieved more non-labeled chunks from the correct document, even though it reached that document less often in the saved Top 10. Unprefixed Content-Anchored reduced that concentration versus Full Late. Its nDCG differences versus Full Late and the available Long Late overlaps were small and their intervals crossed zero.

The analysis verified 13 complete sets of rankings against the pinned ConTEB MLDR train export, covering 8,606 queries, 8,606 source documents and 219,987 candidate chunks. Query and qrel fingerprints were recomputed, native IDs and ordering were checked, and the official scores were reproduced from each saved ranking. The two 2,048-token Long Late runs contribute log-only summary metrics. See [the overview of all 15 configurations](metrics.csv) and [experiment guide](../README.md).

## 1. Independent and the single-positive label

Independent placed the labeled chunk first for **5,211 queries**, versus **4,864** for Full Late. Both retrieved the labeled chunk within the first ten for 6,954 queries. Within those shared hits, differences in the labeled chunk's rank contributed about **59%** of the overall nDCG gap.

This establishes the advantage for the published target. The magnitude attributable to single-positive labeling remains unknown. For example, query `train:5716` asks when Marvel launched its original Star Wars comic series. The labeled chunk `6216_2` and Full Late's first-ranked chunk `6216_0` both state 1977. The official qrel gives credit to `6216_2`. The review export retains the original labels and enables additional judgments.

## 2. Full Late and competition within a source document

Document Hit@K measures whether any of the first K saved chunks comes from the labeled chunk's source document. It is a projection of the chunk ranking. Document rankings from MaxSim would require access to scores over a sufficient candidate set, which this archive lacks.

| Configuration | Doc Hit@1 | Doc Hit@10 | Chunk Hit@1 | Chunk Hit@10 |
|---|---:|---:|---:|---:|
| Independent | 89.31% | 95.77% | 60.55% | 86.30% |
| Full Late | 87.85% | 93.17% | 56.52% | 85.34% |
| Local Contextual 1,024 | 88.47% | 94.28% | 53.61% | 85.28% |
| Sticky 1,024 | 87.80% | 93.89% | 56.89% | 85.52% |
| Anchored 1,024 / k=4 / no prefix | 87.47% | 93.80% | 56.62% | 84.88% |
| Anchored 1,024 / k=8 / no prefix | 87.36% | 93.62% | 56.25% | 84.84% |

| Configuration | Same-doc non-labeled chunks in Top 10, mean | Non-labeled same-doc chunk at rank 1 | Labeled and a higher same-doc chunk in Top 10 | Mean rank margin when both are visible |
|---|---:|---:|---:|---:|
| Independent | 4.527 | 28.76% | 22.51% | +0.305 |
| Full Late | 5.751 | 31.33% | 26.12% | −0.001 |
| Sticky 1,024 | 5.615 | 30.91% | 25.51% | +0.014 |
| Anchored k=4, no prefix | 5.327 | 30.85% | 25.34% | +0.041 |
| Anchored k=8, no prefix | 5.468 | 31.11% | 25.42% | +0.029 |
| Anchored k=4, prefix | 6.629 | 45.45% | 39.33% | −0.803 |
| Anchored k=8, prefix | 6.552 | 43.76% | 37.71% | −0.690 |

Both percentage columns in the second table use all queries. Rank margin is the best visible non-labeled same-document rank minus the labeled rank. Positive values put the labeled chunk earlier. It is observed only when both chunks appear in Top 10, so its denominator varies by configuration.

Of **943 queries** where Independent ranked the labeled chunk first and Full Late did not, **675 (71.6%)** still had a chunk from the correct document at Full Late rank 1. The reverse transition also occurred. The aggregate rise from 4.527 to 5.751 same-document competitors and the increase in competitors overtaking the labeled chunk support the competition part of the hypothesis. Full Late's lower Document Hit@1 and Hit@10 run against the proposed overall document-matching benefit. These rankings measure competition, while changes in embedding similarity remain unobserved. [Aggregate competition](same_document_competition.csv)

## 3. Content-Anchored and competition

Both unprefixed 1,024-token Anchored settings show fewer same-document competitors than Full Late, by **0.425** chunks per query at k=4 and **0.283** at k=8. They also slightly reduce the fraction of queries where a visible competitor outranks the labeled chunk. Both raise Document Hit@10 relative to Full Late and have lower Chunk Hit@10. Fewer visible competitors therefore coexist with fewer labeled hits. Adding the shared document-lead prefix reverses the competition result for both anchor frequencies. Evidence for reduction is specific to the two unprefixed development settings.

## 4. When contextual methods help

Coverage counts unique non-stopword query terms present in the labeled chunk, weighting each by its IDF across the eligible chunks. Each method uses the same four query groups. Method cells show **nDCG@10 / Document Hit@10**. The full CSV includes all 13 variants and the Anchored-minus-Full Late contrast for every Anchored configuration.

| Coverage | Queries | Independent | Full Late | Anchored k=4, no prefix | Independent − Full Late nDCG | Anchored − Full Late nDCG |
|---|---:|---:|---:|---:|---:|---:|
| 0–25% | 270 (3.14%) | 0.1022 / 89.26% | 0.2572 / 88.89% | 0.2237 / 90.00% | −0.1550 | −0.0335 |
| 25–50% | 696 (8.09%) | 0.4022 / 95.83% | 0.4318 / 94.54% | 0.3993 / 94.97% | −0.0295 | −0.0325 |
| 50–75% | 2,257 (26.23%) | 0.6812 / 94.82% | 0.6517 / 93.00% | 0.6554 / 93.71% | +0.0294 | +0.0037 |
| 75–100% | 5,383 (62.55%) | 0.8354 / 96.49% | 0.7923 / 93.28% | 0.7938 / 93.87% | +0.0431 | +0.0015 |

Every archived alternative exceeded Independent in the 0–25% group. Most also exceeded it in the 25–50% group. Independent led both groups above 50%, which together account for **88.8%** of the queries. The k=4 unprefixed Anchored setting improved over Independent in the lowest group and trailed Full Late in both groups at or below 50%. Full Late's low-coverage nDCG gains over Independent occurred alongside slightly lower Document Hit@10 in those groups. This supports a benefit at locating evidence within the retrieved source when the labeled block has few matching terms. Lexical coverage is a proxy for local evidence and the subgroup differences are descriptive. [All lexical comparisons](lexical_coverage.csv)

## 5. Which nDCG differences are distinguishable from zero

Intervals are paired, source-document-cluster percentile intervals with **5,000 resamples** and seed **0**, on the original 0–1 scale. The 1,024-token Long Late overlap of 128 was selected by the archived development rule. The table shows that match and the matched Sticky comparisons. The full CSV additionally includes the other archived Long Late overlap and both prefixed Anchored configurations.

| Treatment − baseline | Mean difference | 95% CI |
|---|---:|---:|
| Independent − Full Late | +0.027432 | [+0.021700, +0.033325] |
| Anchored k=4, no prefix − Full Late | −0.001749 | [−0.006195, +0.002683] |
| Anchored k=8, no prefix − Full Late | −0.003666 | [−0.007670, +0.000194] |
| Anchored k=4, no prefix − Long Late overlap 128 | −0.000515 | [−0.004966, +0.003820] |
| Anchored k=8, no prefix − Long Late overlap 128 | −0.002432 | [−0.006406, +0.001470] |
| Anchored k=4, no prefix − Sticky | −0.004175 | [−0.008623, +0.000251] |
| Anchored k=8, no prefix − Sticky | −0.006093 | [−0.009889, −0.002503] |
| Local Contextual 1,024 − Full Late | −0.013147 | [−0.017481, −0.008729] |
| Local Contextual 2,048 − Full Late | −0.013185 | [−0.017493, −0.008819] |

The intervals exclude zero for Independent, both Local Contextual configurations and unprefixed k=8 Anchored versus Sticky. Both prefixed Anchored configurations have entirely negative intervals versus Full Late, matched Sticky and both archived Long Late overlaps. Both unprefixed Anchored versus overlap-256 intervals also cross zero. These are individual, unadjusted intervals on development data, including comparisons with settings selected on that data. An interval crossing zero leaves the direction uncertain. [All 19 paired contrasts](bootstrap.csv)

## Alternative-answer review

The export contains **150 unique queries and 1,120 competing chunk rows**, with 75 queries favoring each strategy by official nDCG. Every selected case has an absolute query-level nDCG gap of at least 0.30 and a non-labeled same-document chunk at the losing strategy's rank 1. It records query and chunk texts, IDs, ranks and per-query nDCG. Blank rank fields indicate absence from the saved Top 10. Candidate similarity scores and similarity margins were unavailable. The candidates remain unreviewed and no Answer-bearing Recall@10 was computed. The manual review file contains source text and stays in the local archive.
