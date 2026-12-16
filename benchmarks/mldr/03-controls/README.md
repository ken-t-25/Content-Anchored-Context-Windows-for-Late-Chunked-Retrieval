# MLDR Phase 3 · What do content anchors contribute?

**Content anchors reduced the work caused by shifts in chunk positions.** At the primary 4,096-token cap, both policies began with the same 296 groups, embeddings and rankings. Across 900 equal-weight edits, following the content instead of replaying the original anchor positions saved **20.6% of refreshed tokens**, **21.6% of vector writes** and **27.7% of mean warm T4 latency**. For equal-length replacements alone, the direction reversed.

**Retrieval quality remains uncertain.** This exploratory follow-up uses the same 100 MLDR sources and queries examined in Phase 1. The original non-inferiority comparison remains +0.00190 nDCG@10 with a 95% interval of [−0.02333, +0.02807], which crosses the −0.02 margin. The new controls help explain refresh costs. They do not establish quality parity on unseen data.

![Paired refresh costs for replacement, insertion and removal](phase3.svg)

## Why the type of edit matters

Position replay records each initial content anchor by ordinal. Only Content-Anchored recomputes the flag from each chunk's text. Both enforce the same cap and use the same cache. An insertion can move many chunks past the replayed boundaries. With content anchors, an unchanged downstream anchor ends a group and restores alignment for the suffix. Group lengths can differ after an edit.

| Edit, 300 each | CA tokens | Replay tokens | Δ tokens [95% CI] | CA ms | Replay ms | Δ ms [95% CI] |
|:---|---:|---:|---:|---:|---:|---:|
| Equal-length replacement | 1,187.4 | 1,076.8 | +110.6 [+73.4, +153.2] | 31.44 | 28.14 | +3.30 [+2.20, +4.56] |
| Insert copy | 1,258.1 | 1,774.9 | −516.8 [−625.8, −408.8] | 34.09 | 54.18 | −20.10 [−24.48, −15.77] |
| Remove copy | 1,111.9 | 1,628.8 | −516.9 [−626.0, −409.0] | 29.22 | 48.65 | −19.43 [−23.56, −15.36] |

- **Shifts.** Across the 600 insertions and removals, 2,138 original chunk occurrences lay strictly beyond the next unchanged downstream anchor. Content-Anchored rewrote zero of them. Replay rewrote 2,116. These counts include repeated observations of a chunk across histories.
- **Replacements.** For 227 of 300 edits the target's anchor status stayed the same and both policies refreshed identical inputs. Losing an anchor in 46 cases cost an extra 720.4 tokens per case on average. Gaining one in 27 cases cost 1.1 extra tokens on average.
- **Workload sensitivity.** Giving insertions and removals equal shares of the remaining workload, average token costs cross at about 82.4% replacements. This [reweighting](tables/edit_mix.csv) holds measured histories fixed. Real revision sequences may have different costs.

Each history starts at the first, middle or last chunk. We replace it with different text of the same token count, insert its original text after it under a new ID and then remove that copy. The replacement remains. Removal measures undoing the insertion. Arbitrary deletions, semantic revisions and post-edit relevance were not evaluated.

## How much of the original saving survives length matching?

The earlier 49.3% reduction compared Content-Anchored with a 4,096-token Long Late window and 512-token overlap. That comparison includes the effect of using shorter inputs. Phase 3 fitted control lengths on 8,606 development documents and 219,987 native chunks without optimizing quality. Settings were frozen before the evaluation run. Long Late labels below give window / overlap. The two matches target different averages.

| Policy | Mean input | Token-weighted input | nDCG@10 | Recall@10 | Δ nDCG [95% CI] |
|:---|---:|---:|---:|---:|---:|
| Content-Anchored | 792.7 | 1,359.5 | 0.75460 | 0.9500 | reference |
| Position replay | 792.7 | 1,359.5 | 0.75460 | 0.9500 | identical |
| Random positions, 3 seeds | 806.9 | 1,353.6 | 0.75249 | 0.9433 | +0.00211 [−0.02416, +0.02926] |
| Fixed, 7 chunks | 898.8 | 1,044.9 | 0.74818 | 0.9400 | +0.00642 [−0.02506, +0.03865] |
| Long Late, 1,024 / 128 | 867.5 | 973.6 | 0.74772 | 0.9600 | +0.00687 [−0.02816, +0.04157] |
| Long Late, 1,728 / 216 | 1,330.3 | 1,532.5 | 0.75639 | 0.9500 | −0.00179 [−0.02798, +0.02564] |

The mean counts each encoder input once. The weighted mean counts the length seen by each owned target token, including any overlap and special tokens. The 1,024 Long Late mean on development was 926.2 versus 922.9 for Content-Anchored. The 1,728 Long Late weighted mean was 1,621.4 versus 1,623.1. Evaluation lengths drifted. Only position replay matches the full initial layout exactly. The random comparator averages three predetermined hash seeds over document IDs and ordinals. It offers a close match on both observed averages without copying the initial groups.

| Policy | Tokens/edit | Writes/edit | Calls/edit | Reach | Mean ms | p95 ms |
|:---|---:|---:|---:|---:|---:|---:|
| Content-Anchored | 1,185.8 | 7.68 | 0.987 | 3.47 | 31.58 | 90.69 |
| Position replay | 1,493.5 | 9.79 | 1.071 | 5.63 | 43.66 | 125.36 |
| Random positions, 3 seeds | 1,473.0 | 9.60 | 1.077 | 5.73 | 43.24 | 111.60 |
| Fixed, 7 chunks | 1,327.8 | 8.64 | 0.984 | 5.67 | 35.50 | 95.61 |
| Long Late, 1,024 / 128 | 1,482.1 | 8.99 | 1.000 | 5.72 | 35.45 | 84.74 |
| Long Late, 1,728 / 216 | 1,786.4 | 10.97 | 1.064 | 6.29 | 50.86 | 131.11 |

Reach is the farthest rewritten original chunk downstream of the target in chunk positions, or zero if none. For Content-Anchored minus replay the difference is −2.16 [−2.65, −1.69] positions. Differences in writes and encoder calls are −2.11 [−2.64, −1.58] and −0.084 [−0.114, −0.057] per edit. Cache hits can require zero forward calls. Times cover planning, GPU encoding, pooling and in-memory writes.

| Control | Tokens saved | Δ tokens [95% CI] | Time saved | Δ ms [95% CI] |
|:---|---:|---:|---:|---:|
| Position replay | 20.6% | −307.7 [−384.8, −231.2] | 27.7% | −12.08 [−14.98, −9.17] |
| Random positions, 3 seeds | 19.5% | −287.2 [−407.3, −168.0] | 27.0% | −11.66 [−15.76, −7.55] |
| Fixed, 7 chunks | 10.7% | −142.1 [−247.0, −35.3] | 11.0% | −3.92 [−7.68, +0.08] |
| Long Late, 1,024 / 128 | 20.0% | −296.3 [−404.4, −185.4] | 10.9% | −3.87 [−7.55, +0.13] |
| Long Late, 1,728 / 216 | 33.6% | −600.6 [−717.8, −484.6] | 37.9% | −19.28 [−23.44, −14.91] |

The token advantage persists across all five comparisons. Mean latency against the fixed and mean-matched Long Late controls has an interval containing zero. The 49.3% figure therefore cannot be attributed entirely to the anchor rule. Replay relies on the original mask and serves as a diagnostic. Random positions do not test random boundaries keyed to persistent chunk IDs.

## Sensitivity to the cap

| Cap | CA nDCG@10 | Recall@10 | Tokens saved vs replay | Δ tokens [95% CI] | Time saved | Δ ms [95% CI] |
|:---|---:|---:|---:|---:|---:|---:|
| 1,024 | 0.74981 | 0.95 | 26.3% | −293.3 [−361.8, −226.7] | 33.9% | −10.24 [−12.77, −7.84] |
| 2,048 | 0.75276 | 0.95 | 22.0% | −303.9 [−375.2, −233.5] | 27.2% | −10.62 [−13.43, −7.82] |
| 4,096 | 0.75460 | 0.95 | 20.6% | −307.7 [−384.8, −231.2] | 27.7% | −12.08 [−14.98, −9.17] |

Every difference is Content-Anchored minus its control. Savings compare means. Paired percentile intervals use 10,000 resamples of the same 100 sources, seed 0, retaining all queries, positions and edits per source. Comparisons are exploratory and unadjusted. The three caps share documents. Intervals for timing describe source variation on this GPU.

## Verification and scope

- All 24 settings used the original 1,536 chunks, 100 queries and 100 official positive qrels with zero exclusions. We checked 2,400 Top 10 rankings. Four overlapping configurations exactly reproduced Phase 1 vector hashes and rankings. Each replay also matched its corresponding original index.
- The 21,600 body updates and 14,400 no-ops passed their full-rebuild checks. The maximum absolute component error was 3.05e-07. All no-ops used zero encoder calls. The two timed trials per event count as one observation. An offline audit matched all 36,000 cache and write records, including 6,000 shared with Phase 2.
- The CUDA allocator reported one memory warning between indexing results 14 and 15. All 24 settings completed on the T4. There was no change of device, cap or batching policy. [Verification record](checks/300.json)
- The main remaining question is whether the savings hold on real revisions with new judgments for the edited corpus. A persistent-ID random control would help distinguish stable identity from text-derived anchors.

[experiment guide](../README.md) · [Frozen controls](calibration-final/frozen.json) · [All configurations and costs](tables/comparison.csv) · [Indexing time and lengths](quality.csv) · [Paired intervals](tables/paired.csv) · [Per-position costs](tables/strata.csv) · [Mechanism](tables/replay_mechanism.csv)
