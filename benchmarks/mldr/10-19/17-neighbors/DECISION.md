# 17 · Does the neighbor contain what the labeled chunk lacks?

We reused the existing lowercase word tokenizer, stopwords and smoothed IDF on all 219,987 candidate chunks. Coverage is the fraction of the query's distinct non-stopword term weight present. Additional coverage is computed from missing terms in the immediate left and right units, without using a strategy, its boundary or retrieval scores. The 50% and 25-point definitions were fixed in Phase 16. They describe a diagnostic using the known positive. They cannot be used as a free routing signal at query time.

| Number of queries | Condition | Independent | Text anchor | Long Late | Local | Sticky | Full |
|---:|---|---:|---:|---:|---:|---:|---:|
| 428 | Own ≤50%, neighbors add ≥25 pp | .2128 | .3666 | .3864 | .4061 | .3814 | .3868 |
| 538 | Own ≤50%, neighbors add <25 pp | .4024 | .3696 | .3802 | .3516 | .3819 | .3799 |
| 7,640 | Own >50% | .7898 | .7466 | .7503 | .7369 | .7491 | .7508 |

In the first 4.97% of queries, text minus Independent nDCG is +.1538 [.1232,.1841], with Recall@10 .6449 versus .4019. The effect is +.1592 [.0869,.2307] on the two assigned query panels together and +.1525 [.1192,.1866] on the other 347 qualifying queries. These are slices of the same archived development run, not new held-out evidence. On the 538 other low-coverage targets, text minus Independent is −.0328 [−.0560,−.0098]. Weak standalone lexical coverage alone does not predict a gain.

Against Local in the 428, text trails by .0395 [−.0638,−.0166]. This is an advantage for context as a family. We have no basis for calling it specific to text hashing.

**Decision.** Does the exact group omit the useful adjacent term mass? Test actual accessible adjacent gain within the same 428 queries. Compare the frozen k=8 grouping to the archived k=4 configuration at 4096, no prefix. Check whether a previously blocked neighbor becomes accessible, relative to never blocked and always blocked controls. Report the reverse transitions and the effects of all other changes to the candidate index.
