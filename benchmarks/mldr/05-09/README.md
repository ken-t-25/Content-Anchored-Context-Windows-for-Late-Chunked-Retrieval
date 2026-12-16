# What does the content anchor actually buy?

**CSC2508 · Five adaptive investigations, Phases 5–9 · 16 December 2026**

**Decision.** Keep a narrow systems claim. With fixed retrieval units, a boundary determined by each current unit can travel with unchanged material after an insertion or deletion. It can also be reconstructed without a durable chunk-ID map when two ingest routes converge on the same text. We found this combination in the proposed method. We did **not** establish that hashing the full UTF-8 text is necessary, that it gives the best retrieval quality, or that it is the fastest approach.

![Displaced context reuse and measured vector changes](revision-evidence.png)

The left column counts identical encoder inputs and target spans across edits. The right counts numerical differences for the **same final version** after direct versus sequential ingestion. Lower is preferable on the right. Shorter groups and fewer neighbors can increase reuse. Context size alone cannot substitute for a retrieval evaluation.

## How the evidence changed the question

| Phase | Observation | Implication for the next decision |
|---|---|---|
| [5 · Quality](05-quality/DECISION.md) | On the original 100 MLDR queries, text versus three-seed ID hash nDCG@10 was 0.75460 versus 0.75249. The paired difference was +0.00211 [−0.02416, +0.02926]. The other two caps also crossed zero. | No clear quality advantage. Test ID availability instead. |
| [6 · Identity](06-identity/DECISION.md) | Across 720 controlled MLDR training edits, 10% synthetic key churn favored text over unprotected ID hashing by 264 tokens. An exact-match alias table reversed the comparison by 181 tokens. | Take alias recovery seriously. Move from one-edit simulations to natural revisions. |
| [7 · Natural revisions](07-revisions/DECISION.md) | In 346 changed, jointly eligible papers, text refreshed 85.4% of a rebuild and exact carry 84.9%. The paired token difference was +30 [−28,+87]. Rebuilding carry from new IDs alone changed 83.4% of paper-seed layouts. | Test whether carry still depends on history when both paths start from the same manifest. |
| [8 · Paths](08-histories/DECISION.md) | Among 104 eligible three-version histories, carry changed the final partition in 141 of 312 paper-seed cases. A catalog retaining all observed versions still differed in 138. With a shared frozen v1 dictionary, disagreement fell to zero. | Check whether the effect reaches the actual embedding. Challenge the joint claim with other reproducible policies. |
| [9 · Counterexamples and T4 validation](09-validation/DECISION.md) | Text preserved 24.4% of displaced targets' exact contexts, ordinal 1.1% and carry 24.1%. The T4 detected path-dependent vectors in 0, 0 and 1,047 of 3,941 final units respectively. Token and length hashing also protected displaced units. | Stop after five phases. The system property is supported. Exclusivity of the particular hash is not. |

## Where the advantage appears

**After a position shift.** There were 1,261 unique unchanged targets at different positions. Content preserved 308 exact contexts. Individual long papers contribute more shifted targets, so we also compared the 67 affected papers at equal weight. Content exceeded ordinal hashing by **10.70 percentage points** [5.62,16.32]. It was higher on 20 papers, tied on 44 and lower on 3. Among unmoved survivors the difference was −2.98 points [−6.56,0.74]. A long unchanged run can retain entire groups after the next common cut. An isolated unchanged paragraph surrounded by edits usually cannot. For the 154 first revisions retaining less than half their paragraphs, content still needed 99.3% of a rebuild.

**When replicas skip revisions.** Both replicas start from version 1. One jumps to version 3 and the other processes version 2 first. A first-seen alias may encode that earlier encounter and move a grouping boundary even though the final text is identical. With seed 0, carry changed the layout for 46 papers and changed 1,047 target vectors beyond the numerical tolerance. Among those vectors, median cosine was 0.99678. Across the full 3,941, 94 fell below 0.95. All routes still matched full rebuilds under their own grouping states. This is observable history dependence, with unknown relevance impact. Stable upstream IDs or a canonical shared manifest can also eliminate it.

**When physical work matters.** Across both transitions, text used 6,073 refreshed input tokens per paper versus 7,869 for Long Late 4096/512, a 22.8% reduction. Long Late supplied more context. Against fixed groups of eight the difference was only −42 [−262,+172]. Independent used 3,751 with no neighbor context. On the T4, text, carry and ordinal took 201.7, 200.3 and 203.8 ms per two-step history. Costs exclude preprocessing and alias construction. All had to write new storage keys. No wall-clock victory follows from this run.

## What limits a novelty claim?

A hash of token IDs delivered 25.7% shifted-context reuse and 6,039 refreshed tokens at a very similar mean context (1,405 versus 1,401). Even a hash of paragraph length delivered 31.6% with shorter contexts (1,154). Neither of these alternatives received a retrieval evaluation. Both can regenerate a partition from the current snapshot alone. Raw-text anchors can also change under token-equivalent text normalization. The evidence points to **a stable signal attached to each retrieval unit**, with no demonstrated need for a semantic signal or for this particular digest input.

The practical comparison is against ordinal boundaries when content shifts and against carried aliases when replicas require identical rebuilds. This does not make either competitor universally worse. Independent and Local also give deterministic results for the same final input. The trade-offs are the context available to each target and the amount of overlapping work.

[Earlier research by Bian et al.](https://arxiv.org/abs/2610.31019) already measures recomputation for content-defined retrieval chunks under real document changes. Our defensible angle is to hold retrieval units fixed, study **contextual encoding groups** separately, and test whether incremental policies converge on identical contextual embeddings. This is a research framing. The experiments do not establish priority.

## Scope and stop rule

Phase 5 reuses archived rankings from an already analyzed MLDR evaluation set. Phase 6 uses MLDR train. The subsequent phases use [arXivEdits](https://arxiv.org/abs/2210.15067) [training data](https://github.com/chaojiang06/arXivEdits/tree/main/data/sentence_alignment), with reconstructed paragraph units and no retrieval labels. No new held-out tuning or search was run. These are linked, exploratory questions with overlapping sources and unadjusted, source-paired 95% intervals. They cannot establish superior retrieval, formal equivalence or a new non-inferiority result.

We stopped at the requested five-phase limit. A different conclusion would require independent labeled revision data and matched-context controls, especially the token and length alternatives. No further phase has been started.

[How the measurements work](METHODS.md) · [Paper-level contrasts](09-validation/paired.csv)
