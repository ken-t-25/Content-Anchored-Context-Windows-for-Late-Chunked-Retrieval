# Phase 8 · Same paper, same destination, different update path

We used all 138 papers with a third revision in the same training source. For 104 all three versions fit the model. The remaining 34 stay separate. There is no dependency on query labels. Version 1 and version 3 are identical on both paths. Only one path processes version 2. The available encoder cache is that of the immediate predecessor, and the alias catalog may live longer.

| Rule | Different final partitions out of 312 paper-seeds | Different final addresses, pooled | Mean two-step input tokens |
|---|---:|---:|---:|
| Current text | 0 of 104 deterministic | 0% | 6,073 |
| Current tokens | 0 of 104 deterministic | 0% | 6,039 |
| Version-specific ID | 0 | 0% | 8,330 |
| Current ordinal | 0 | 0% | 6,278 |
| Previous manifest carry | 141 | 26.01% | 6,068 |
| All observed versions catalog | 138 | 25.03% | 6,068 |
| Frozen version 1 dictionary | 0 | 0% | 6,444 |

For carry, 59 of 104 papers differed in at least one seed. The average rate across three seeds was 45.19% [36.86%, 53.53%]. The direct cache would need 1,163 [882,1,470] extra input tokens on average to provide the complete two-step target layout. This is a separate hypothetical reconciliation cost. Do not add it to normal updates. Of 82 papers in which both transitions changed tokens, 117 of 246 paths differed. In the separate long-source group 80 of 102 paths differed.

Two-step text minus carry work was +4 [−142,+143] tokens. Text minus ordinal was −205 [−422,−7]. Text minus frozen dictionary was −371 [−618,−149]. These are paired exploratory comparisons, with multiple controls and no correction. The frozen dictionary shows that persisting shared state can remove history dependence. A paragraph present in versions 2 and 3 but absent in version 1 can get an alias from version 2 on just one route. Retaining all observed aliases does not solve a skipped version.

An address here is the entire token input and the exact target pooling span. Distinct addresses do not establish different embeddings or search quality. A path-dependent update is allowed for a stateful design. It is only a downside if two ingest paths must produce interchangeable indexes. This is a repeated-measures subset of Phase 7, not independent replication.

**Decision for the final phase.** Keep this 104-paper set fixed. Challenge the apparent combination of inexpensive updates and reproducibility with fixed-count, position, local and windowed baselines and a second content rule. Evaluate the role of shifted surviving paragraphs. Examine whether changes in address correspond to actual embedding drift on CUDA if the authorized runtime is available. Conclude after this phase.

[Means](means.csv) · [Paired differences](paired.csv)
