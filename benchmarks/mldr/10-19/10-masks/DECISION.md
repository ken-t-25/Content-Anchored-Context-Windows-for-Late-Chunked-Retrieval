# 10 · Salt sensitivity and context length

We started where Phase 9 left a counterexample. The original three length hashes saved 256 tokens per two-step paper history, but their groups were shorter. We kept all 104 sources, both transitions, the 4,096 cap and k=8, and replayed 64 deterministic hash realizations for each of four rules. The original results reproduce exactly. This is a boundary diagnostic with no new embeddings.

| Rule | Effective context, mean ± SD over salts | Refreshed tokens, mean ± SD | Pooled shifted reuse |
|---|---:|---:|---:|
| Text | 1,363 ± 56 | 6,099 ± 82 | 22.89% |
| Tokens | 1,366 ± 53 | 6,090 ± 71 | 24.06% |
| Length | 1,353 ± 188 | 6,044 ± 197 | 24.30% |
| Position | 1,368 ± 52 | 6,281 ± 62 | 0.37% |

Averaging all 64 still favored length by 55 input tokens [27,84] per source. Its average context varied 3.37 times as much across masks. In a four-fold sensitivity check each training fold chose eight masks closest to the original text rule's mean context, without inspecting work. On excluded papers the contexts averaged 1,401 for text and 1,417 for length. Text minus length was −48 [−203,101] tokens. Text minus token hashing was −9 [−137,116]. Text minus position was −212 [−419,−17]. These exploratory source intervals condition on mask choices. Matching one mean cannot equalize the full context distribution.

**Decision.** The earlier three seeds overstated the size of the length result. Test whether hashing a small set of distinct lengths creates a deployment problem. Quantify variability on native MLDR units and the project's fixed-token SciFact pipeline, before looking at any new relevance scores.
