# 14 · Matching final text can still produce different rankings

GPU run complete. 768 source queries, 20,498 native candidate chunks, eight terminal layouts. The final article is the original unmodified training snapshot. The histories that lead there are synthetic. All eight layouts use the same Jina model and queries and retain every candidate. We audited the SHA-256 receipt, all 24 checkpoint blocks and 6,144 layouts, and recomputed every metric from the downloaded rankings. The T4 reported allocation warnings but completed all blocks and arms with the same configuration.

| Terminal layout | Mean context | nDCG@10 | Recall@10 |
|---|---:|---:|---:|
| Carry, direct | 1,529 | .72331 | .88542 |
| Carry, sequential | 1,529 | .72777 | .88932 |
| Text hash | 1,498 | .71218 | .88281 |
| Token hash | 1,508 | .72984 | .88672 |
| Length, seed 0 | 1,312 | .71998 | .87891 |
| Length, seed 24 | 1,531 | .72645 | .88542 |
| Ordinal | 1,548 | .71868 | .88151 |
| Independent | 154 | .75351 | .89974 |

On two routes to the same endpoint, carry changed the first result for 50 queries, its correctness for 25, top-ten membership for 392, any order within the top ten for 529, the positive's top-ten rank category for 74 (outside treated as one category), and Recall@10 for 11. Mean overlap was 92.88%. Signed sequential minus direct nDCG was +.00447 [−.00226,+.01155]. It improved 39 queries and hurt 35. Mean absolute change was .02380 [.01740,.03071]. Results demonstrate instability, with no established direction of quality change.

Text minus token was −.01766 [−.03158,−.00440] with similar mean context. Text minus balanced length was −.01427 [−.02753,−.00126]. These are exploratory, single-mask comparisons in a reduced development corpus. Text minus Independent was −.04133 [−.05985,−.02275]. There is no evidence here supporting superiority of the exact text mark.

**Decision.** Fifteen rank changes occurred with an unchanged positive address. Use the saved score distributions to separate positive score changes, within-source competition and cross-source competition. Afterwards investigate whether the unexpected text versus token result is robust on unseen panel data. No change of primary metric.
