# Phase 6 · Which part of the advantage requires losing IDs?

We replayed 720 independent edits from Phase 4, equally weighting the 60 train sources. Every policy saw identical updates and storage IDs. For each original key one fixed uniform hash draw determines whether the key changes to an epoch-specific string. The six rates are nested scenarios, not empirical estimates of ID loss. New insertions already have a fresh key. The exact carry policy first reserves surviving keys, then assigns available old keys FIFO to identical token sequences. Only the grouping aliases are transferred. The full encoder input cache remains available to every arm.

| Probability of key replacement | ID hash | ID with exact carry | Content minus ID [95%] | Content minus carry [95%] |
|---:|---:|---:|---:|---:|
| 0% | 1317 | 1317 | +183 [27,347] | +183 [27,347] |
| 5% | 1536 | 1319 | −36 [−218,140] | +181 [25,345] |
| 10% | 1764 | 1319 | −264 [−487,−44] | +181 [25,345] |
| 25% | 2260 | 1324 | −760 [−1060,−465] | +176 [19,342] |
| 50% | 2854 | 1337 | −1354 [−1720,−1012] | +163 [6,329] |
| 100% | 3429 | 1360 | −1930 [−2364,−1529] | +139 [−19,305] |

These are mean refreshed input tokens per edit, lower is better. Text anchors cost 1,499.78 at every rate. ID and ordinal masks are averaged over the same three seeds as Phase 5. All 2,160 zero-loss token and vector predictions for content, ordinal and seed-0 ID reproduce the GPU log. The 10% point is a tested scenario, not a universal threshold. With complete rekeying, carry recovers 15,564 of 15,924 surviving keys, missing the replacement targets. Raw-key writes still increase to 22.37 per edit even for text anchors. Caching computation cannot make a primary-key change disappear.

A token digest needed 1,233.46 tokens and the ordinal control 1,816.45. Different realized group lengths confound direct comparisons of independent masks. The token digest is another content anchor.

**Decision.** Do not claim a general win over stable IDs. Test actual successive paper revisions using new per-version IDs, including the cheap carry control. Measure both work and whether a rebuild from current records alone recreates each layout. The underlying text revisions are real. The identity contract is imposed by us.
