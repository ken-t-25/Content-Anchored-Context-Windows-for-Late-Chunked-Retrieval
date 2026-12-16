# 19 · An adjacent boundary and a low-gain comparison group

**Stop here.** The signal is about which terms can be seen. It has not established a unique advantage of the original text hash.

From the 966 low-coverage targets, select the side with greater missing-term mass, left on ties. The cut is always after the earlier chunk. Keep the 236 with a k=4 mark at that specific boundary. Compare the same two archived rankings per query, measuring the change in nDCG@10 from k=4 to k=8. A hash remainder of 4 modulo 8 removes the mark. Zero retains it. No selected boundary key repeats. Across these sources the selected side is visible at k=8 exactly when that mark disappears.

| Neighbor union | Removed, n | Mean change | Retained, n | Mean change | Removed less retained, 95% interval |
|---|---:|---:|---:|---:|---:|
| Adds ≥25 points | 66 | +.1581 | 41 | +.0338 | +.1244 [.0386,.2143] |
| Adds <25 points | 56 | +.0248 | 73 | +.0053 | +.0195 [−.0348,.0770] |

The difference of these two contrasts is +.1049 [.0021,.2102]. For Recall@10 it is +.0069 [−.1763,.1886]. Intervals use 10,000 source draws within the four strata, paired on k. Restricting the high-gain group to a single neighbor providing ≥25 points gives +.1177 [.0156,.2233]. The 66 here and the 58 in Phase 18 differ by design. Phase 18 uses a threshold crossing in the total accessible neighbor mass. Here a particular hash mark is required, even if the other side already provides enough coverage.

Among the two groups with the mark removed, a greedy one-to-one match by side, log context lengths, log target length and own coverage gives 56 pairs. The difference in changes is +.1305 [.0396,.2228]. **Balance is imperfect.** Mean target coverage differs by −.0796, and mean k=8 context by +114 tokens. The paired interval conditions on these matches. This check cannot separate evidence from all context-length and difficulty effects.

Of 43 qualifying sources on the smaller T4 panel, 17 change access status across seven contextual endpoints. Within those 17, average the visible and blocked outcomes separately for each source, then compare. Visible minus blocked is +.1783 [.0285,.3363], or +.1798 [.0383,.3286] after omitting both carry endpoints. This is a selected, overlapping consistency check.

The hash is deterministic. The whole index changes with k, including competitors. Low-gain neighbors can still provide semantic context. The contrasts are exploratory, conditional on fixed candidate pools and unadjusted for adaptive comparisons. The nDCG interval nearly touches zero, and the evidence for a difference in hit rates is weak. This is a mechanism hypothesis, not a routing rule or a causal estimate. See [strata](strata.csv), [contrasts](factorial.csv), [matched balance](balance.csv) and [panel](panel_contrasts.csv).
