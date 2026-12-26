# 11 · When length stops identifying boundaries

We counted potential cuts after every nonterminal unit, before cap enforcement. If independent hashes of distinct keys mark a cut with probability p, and key j accounts for fraction w_j of eligible positions, the across-mask variance of the corpus cut rate is p(1−p) times the sum of squared key shares. The reciprocal of that sum measures the effective number of keys. A shared length is a shared draw. This calculation concerns cut density, not downstream quality.

On the 211,381 native MLDR training positions, effective keys were 180,699 for text and 200 for length. The implied standard deviations of the corpus cut rate were 0.078 versus 2.34 percentage points. For three-version arXivEdits, the empirical mask SD was 0.79 versus 2.84 points over 64 masks.

On SciFact, title plus body and the project token-span code reproduced 29,726, 16,193 and 9,356 units at 64, 128 and 256. Every possible interior cut in each run has exactly one length. All or none are marked. At 128 tokens 14 of 64 length masks marked every interior boundary and the other 50 marked none. Seed 0 marked all, while text marked 12.43%. Capacity can still force cuts. This degeneracy is exact, even for a very large corpus.

**Decision.** A fine-grained key avoids this length collision, but fixed chunking can itself drift after token edits. Test whether any context-level resynchronization survives a misaligned change, keeping the underlying token stream and edit identical across unitization policies.
