# What does a content anchor contribute to late chunking?

**CSC2508 · Adaptive follow-up, Phases 10–19 · 16 December 2026**

**Stop at ten rounds.** The strongest case for Content-Anchored is reproducible grouping after edits when the upstream system preserves retrieval units but changes their IDs. Two ingest paths reaching the same ordered text yield the same groups without an alias history. The experiments show why that property can matter for search. Other rules also have it. The evidence does **not** establish that hashing the raw text is uniquely necessary, that it maximizes retrieval quality, or that it minimizes work.

![Rank changes on the T4 panel and paired nDCG differences on low-coverage training queries](ranking-and-coverage.png)

The left panel measures instability of an alternative ID policy. The right panel measures retrieval quality using archived full-corpus runs. They use different candidate pools. Intervals are exploratory and unadjusted.

## 1. A concrete operational advantage

Consider a document re-imported with fresh IDs. One worker sees revisions 1 and 3. Another sees 1, 2 and 3. Both end with identical ordered retrieval chunks. A policy called *exact carry* matches identical token sequences to the preceding snapshot, carrying forward aliases in occurrence order, and uses those aliases to choose group boundaries. A newly introduced unit can inherit the alias assigned when first seen. Different paths can therefore choose different context windows. This policy is an experimental control, distinct from the project's Sticky baseline.

For the original anchor, each unit's mark depends only on its current text. Given the same ordered units, fixed tokenizer, cap and deterministic overflow rule, each step has the same accumulated length and mark, so every cut and pooling span also agrees. This argument concerns grouping. Identical search scores additionally require reproducible encoding, scoring and tie breaking.

On 8,063 eligible [MLDR training sources](https://huggingface.co/datasets/illuin-conteb/mldr-conteb-train) with at least eight chunks, we created an earlier snapshot missing an interior quarter, restored all but one missing unit in an intermediate snapshot and ended at the original labeled corpus. With fresh IDs and seed 0, exact carry changed the final grouping in 5,266 sources. The official positive had a different encoder input or pooling span in 2,438 cases (30.24%). The experiment measures the consequence of an imposed history, not the rate at which production IDs change.

**The changes reached retrieval.** We encoded 768 sources with 20,498 candidates in eight terminal layouts using Jina v2 small English on a Colab Tesla T4. Each layout used the same queries and candidate IDs. The direct and sequential carry layouts changed the top result for 50 queries (6.51%), whether that result was the positive for 25, and the positive's top-ten rank category for 74 (9.64%). For 392 queries at least one top-ten member changed, while the average overlap remained 92.88%. Hit@10 changed for 11. These rates overlap.

Across all queries, 39 improved and 35 deteriorated in nDCG@10. Mean absolute change was .02380 [.01740,.03071]. The **signed** change was +.00447 [−.00226,.01155]. A small change in the mean conceals individual ranking changes. Using the saved scores, exchanging the entire labeled source alone reproduced 68 of the 74 new rank categories. Changing only the positive moved 46 of 74. Sibling and outside scores can also move ranks. The data support a reproducibility benefit relative to this alias policy. They show no systematic quality penalty from following either path.

[History construction](13-exposure/DECISION.md) · [T4 rankings](14-retrieval/DECISION.md) · [Score attribution](15-attribution/DECISION.md)

## 2. Which alternatives survive the controls?

| Question | Result and next step |
|---|---|
| [10. Was the earlier length-hash saving robust?](10-masks/DECISION.md) | On 104 three-version [arXivEdits](https://arxiv.org/abs/2210.15067) papers, expand from the earlier controls to 64 salts. The length advantage shrank from 256 to 55 refreshed tokens per two-edit history. With four-fold context matching, text minus length was −48 [−203,101], text minus token −9 [−137,116] and text minus position −212 [−419,−17]. Check why length varies. |
| [11. Can length be trusted for fixed chunks?](11-collisions/DECISION.md) | All interior fixed-size units in each SciFact run had the same length. With 128 tokens, 14 of 64 length masks marked all boundaries and 50 marked none before the cap. The original text rule marked 12.43%. Test how boundaries themselves survive shifts. |
| [12. Can anchors rescue arbitrary re-chunking?](12-boundaries/DECISION.md) | A one-token prefix on 1,024 MLDR sources cost 33.22% of a rebuild with native units and token-derived marks, versus 99.59% for ordinal marks. Re-splitting into 128-token units from zero left no surviving exact unit and cost 100% for both token anchors and Independent. A 128-token aligned insertion restored reuse. These are work counts for a token-hash control. |
| [13–15. Does route dependence reach ranking?](14-retrieval/agreement.csv) | Yes for exact carry, under the stated scenario. After locating the changes, test whether the original text rule is even the best reproducible alternative. |
| [16. Did a disjoint multi-mask replication finish?](16-replication/DECISION.md) | No. All 7,680 planned layouts passed the input audit. Colab ended after 11 of 24 temporary blocks, before ranking. Reconnection returned the GPU usage limit. No blocks were recovered or scored. The planned comparison of raw text versus tokens across new masks remains open. |

The 64-mask natural-history means for unchanged but displaced units were 22.89% exact context reuse for text, 24.06% for tokens and 0.37% for position. Position also reconstructs groups from the current snapshot. It changes marks when units move. Token hashing is the strongest counterexample to exclusivity because it can both follow unchanged units and reconstruct from the current snapshot. Durable upstream IDs or a shared fixed dictionary may also resolve the history problem at different operational costs. Independent has very cheap updates when original chunks persist, without providing contextual late pooling.

On the smaller T4 panel the original text mark scored .71218 nDCG@10, token .72984, calibrated length .72645 and Independent .75351. Text minus token was −.01766 [−.03158,−.00440] with mean target contexts of 1,498 and 1,508 tokens. This negative result is **one mask on one panel**. The failed replication cannot be replaced by runs that did not include token hashing.

## 3. Which queries benefit from contextual encoding?

As a separate check after the interruption, we validated six archived runs on 219,987 native candidates. Restricting only the queries to panels A and B gave text minus Independent differences of −.04447 and −.03776. Both intervals excluded zero. These panels share a candidate library. We then defined a diagnostic that uses the official positive and counts distinct non-stopword query terms weighted by corpus IDF. Neighbor gain is the proportion of additional query weight supplied by the two immediate neighbors together. The cutoffs were fixed before scoring the strata. No qrels were changed.

| Labeled chunk and neighbors | Queries | Independent | Text k=8 | Local | Full Late | Text − Independent | Contribution to overall gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Own ≤50%, gain ≥25 pp | 428 | .2128 | .3666 | .4061 | .3868 | +.1538 | +.00765 |
| Own ≤50%, gain <25 pp | 538 | .4024 | .3696 | .3516 | .3799 | −.0328 | −.00205 |
| Own >50% | 7,640 | .7898 | .7466 | .7369 | .7508 | −.0432 | −.03835 |
| All training queries | 8,606 | .7369 | .7042 | .6963 | .7095 | −.0328 | −.03275 |

Each row contributes its mean difference times its share of all queries. The first row represents 4.97% of queries. Its gain of +.1538 [.1232,.1841] persists in both the assigned panels together (+.1592) and the remaining qualifying queries (+.1525). Recall@10 is .6449 versus .4019. Local Contextual still exceeds text by .0395 [.0166,.0638] there. Most of the overall deficit comes from the 7,640 targets that already contain more than half the weighted query terms. These are official single-positive scores. They do not measure whether unlabeled neighbors also answer the question.

[17. Strata and paired comparisons](17-neighbors/DECISION.md) · [All six methods](17-neighbors/scores.csv) · [Full-corpus means](16-replication/archive_summary.csv)

### Does the target group actually contain the missing terms?

**[18. Access](18-access/DECISION.md)** Changing the archived text rule from k=4 to k=8 at a 4,096-token cap allows 58 of those 428 targets to cross the 25-point threshold for accessible immediate-neighbor terms. They improve from .1740 to .3507, a difference of +.1767 [.0941,.2603]. For the 337 already above threshold, the difference is +.0090 [−.0051,.0239]. Mean context for the 58 grows from 542 to 1,577 tokens. Ranks also change for positives whose own group did not change. These observations motivated a control for other effects.

**[19. Falsification check](19-falsification/DECISION.md)** Select the more informative adjacent side without using rankings, then require a k=4 hash cut on that side. Among 236 such cases, compare k=8 minus k=4 under removed and retained cuts. The contrast is +.1244 when the two neighbors together supply ≥25 points and +.0195 otherwise. The difference between contrasts is +.1049 [.0021,.2102]. The analogous Recall@10 interval spans zero widely. Matching by direction, context growth, target length and coverage still leaves an eight-point coverage imbalance. The outcome supports further scrutiny of boundary placement. The data cannot isolate a causal effect of lexical access. The subset requires knowing the labeled target and cannot directly select a policy at serving time.

## Decision for the project

Keep the systems result and its explicit dependencies. Fixed retrieval chunks allow the project to separate reuse of encoder windows from changing the indexed units themselves. The useful comparison with content-defined retrieval chunking is discussed in the [protocol and literature notes](PROTOCOL.md). A claim of algorithmic novelty would require a separate prior-art assessment.

Drop a general retrieval-win claim and a raw-hash necessity claim. Archive the multi-mask GPU replication as unfinished. If the project is reopened, completing that exact replication is the first unresolved check. A new policy that selectively keeps useful neighbors would need a relevance-independent signal and fresh validation. Nothing here licenses tuning on held-out labels.

All new MLDR work used the training split. Intervals are pointwise 95% from 10,000 source resamples, conditional on the selected data and candidate sets. Repeated adaptive comparisons, including the last interval barely clearing zero, limit interpretation. No new held-out measurements, production latency comparison or end-to-end deployment guarantee is implied. See [experiment guide](../README.md).
