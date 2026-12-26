# Phase 7 · Natural revisions with no durable paragraph IDs

We used all 526 first-to-second revision pairs in the [arXivEdits training file](https://github.com/chaojiang06/arXivEdits/tree/main/data/sentence_alignment) from [Jiang et al.](https://arxiv.org/abs/2210.15067). Sentences are sorted and joined within the corpus paragraph identifiers. A paragraph is a proxy retrieval unit. These are natural edits and an imposed ID contract. The experiment does not use a retrieval benchmark, infer QA relevance or import the corpus alignment labels.

## Eligibility and estimand

408 pairs fit the 8,192-token limit in both versions, including two with an indivisible paragraph over the 4,096 soft cap. Each such paragraph is a singleton. The primary stratum has 346 token-changed pairs. Another 62 are identical at the paragraph-token level. 117 pairs exceed the whole-document limit but every paragraph fits the model. These appear only in separate grouped-policy diagnostics. One source has a 20,519-token paragraph and is excluded. No truncation. All work is a structural count of unique wrapped token sequences absent from the preceding cache, with the same 4,096 cap, k=8 and no prefix except for the full and independent endpoints.

| Policy | Mean tokens | Mean share of own rebuild | Context per unit | Content minus policy in tokens [95%] |
|---|---:|---:|---:|---:|
| Text anchor | 3,859 | 85.37% | 1,396 | — |
| New ID namespace | 4,499 | 99.56% | 1,428 | −640 [−766,−525] |
| Current ordinal | 3,906 | 85.97% | 1,392 | −47 [−116,20] |
| Exact token carry | 3,830 | 84.88% | 1,410 | +30 [−28,87] |
| Token anchor | 3,836 | 85.54% | 1,447 | +24 [−49,96] |
| Greedy pack | 4,387 | 97.93% | 3,228 | See paired.csv |
| Independent | 2,560 | 56.03% | 144 | See paired.csv |
| Full document | 4,511 | 100.00% | 4,511 | See paired.csv |

The context column averages the wrapped group length over target units, then over papers. Its values demonstrate why the independent and full endpoints are cost references only. Context length does not establish equal retrieval utility. The three ID policies start identically per seed. New IDs are version-specific, ordinal uses current positions and carry inherits aliases for exactly matched token sequences. ID results average three seeds per paper. Paired intervals resample papers, not paragraphs or seeds.

The average changed target retained 54.0% of its paragraphs by exact token equality. For the 192 sources with at least half retained, text anchors cost 74.2% of a fresh rebuild. For the other 154 they cost 99.3%. In the separate 108 changed long pairs, text minus ordinal was −328 [−629,−51] tokens, while text minus carry was +118 [−53,309]. These are exploratory strata.

## Decision

Exact carry competes on work. However, in 866 of 1,038 changed paper-seed combinations (83.43%), rebuilding the target from its current version keys alone yields different boundaries from the carried layout. 73.68% of target paragraph input-and-span signatures differ across those two modes, pooled over all cases. Persisting the alias table resolves this discrepancy. It is a dependency, not a demonstrated cache bug. A new namespace is also avoidable by deriving a key from content.

Next, compare two ingestion histories that **both start from the same manifest**, skip or include version 2 and end at exactly version 3. This avoids relying solely on an alias-loss counterfactual. Measure disagreement and actual input overlap. Include a control that keeps all previously seen versions.

[Means](means.csv) · [Paired contrasts](paired.csv)
