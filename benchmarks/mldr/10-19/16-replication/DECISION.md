# 16 · Independent sources and a failed replication attempt

The second panel consists of the next 768 disjoint source hashes and 20,661 chunks. We verified all 7,680 planned layouts against native training data. No exact normalized query texts overlap the first panel. On a Tesla T4, the fresh ten-policy trial completed 11 of 24 encoding blocks, then Colab ended the runtime. Reconnection returned a GPU usage-limit message and session management showed no active session. No per-policy rankings were generated. The lost blocks were temporary. They are excluded from every statistic. The disjoint text-versus-token and multi-salt quality comparisons remain unresolved. The first panel is archived intact.

**Available independent check.** We separately verified six pre-existing full-corpus MLDR train runs against the pinned fingerprints, run ID and all 51,636 top-ten rankings. Restricting queries alone to the two hash panels leaves 219,987 candidates for each and does not reproduce smaller-corpus scores.

| Archived nDCG@10 | Panel A | Panel B |
|---|---:|---:|
| Independent | .71871 | .75051 |
| Text hash | .67424 | .71275 |
| Long Late 4096/512 | .68793 | .71653 |
| Local 1024 | .68217 | .69785 |
| Sticky 4096 | .68411 | .71514 |
| Full | .68997 | .71485 |

Text minus Independent was −.04447 [−.06444,−.02437] and −.03776 [−.05600,−.02068]. Against Long Late the direction was negative in both panels, with the second interval crossing zero. The two query panels share a candidate library. They are not independent corpus replications. No token-hash rankings exist in that prior sweep.

**Decision.** Check a concrete moderator of the Independent gap on the verified archive. Use the original IDF vocabulary and stopwords. Define a target needing adjacent evidence as covering at most 50% of weighted query terms, with the two immediate neighbors adding at least 25 percentage points. Fix the definition before scoring. Compare against low-coverage targets lacking that signal, and against high-coverage cases. Compare the first 1,536 queries to the remaining 7,070 as a stability check. These are all exploratory train results.
