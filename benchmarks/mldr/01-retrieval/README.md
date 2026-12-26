# MLDR Phase 1 · held-out retrieval

**The frozen comparison did not establish non-inferiority.** Content-Anchored scored 0.75460 and Long Late scored 0.75270 on chunk nDCG@10. The difference was **+0.00190** with a 95% source-paired interval of **[−0.02333, +0.02807]**. The lower endpoint fell 0.00333 below the study margin of −0.02. The interval allows both a loss beyond that margin and an improvement. The data establish neither superiority nor inferiority.

Both methods retrieved the labeled chunk for the same 95 of 100 queries. Content-Anchored improved its rank on 10 queries, reduced it on 14, and tied on 76 including the five misses. The mean reflects the size of rank changes as well as the count. The single official positive per query leaves other possible answers unjudged.

![Paired differences and the non-inferiority threshold](contrast.svg)

## Primary results

The primary profile uses the development selection for each method. Content-Anchored uses k = 8 with no prefix. Long Late uses a 512-token overlap. The title field is empty throughout this export, so Independent + Prefix prepends up to 64 tokens from the first chunk, including for that chunk itself. Only the target span contributes to its pooled vector.

| Method | Setting | nDCG@10 | Recall@10 | Hit@1 | Encode s | Input tokens | GPU calls | Groups |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Independent | Native chunk | 0.74065 | 0.92 | 0.58 | 3.19 | 237,123 | 96 | 1,535 |
| Independent + Prefix | Lead ≤64 | 0.63600 | 0.93 | 0.39 | 4.43 | 334,520 | 96 | 1,536 |
| Full Late | Whole document | 0.75270 | 0.95 | 0.54 | 7.33 | 234,254 | 68 | 100 |
| Long Late | 4,096 | 0.75270 | 0.95 | 0.54 | 6.98 | 237,852 | 75 | 107 |
| Local Contextual | 1,024 · radius 1 | 0.74141 | 0.93 | 0.54 | 10.11 | 677,394 | 98 | 1,536 |
| Sticky ID Groups | 4,096 | 0.75270 | 0.95 | 0.54 | 7.22 | 234,268 | 70 | 107 |
| **Content-Anchored** | **4,096** | **0.75460** | **0.95** | **0.56** | **5.14** | **234,646** | **53** | **296** |

All methods produced 1,536 normalized vectors in native chunk order. A repeated Independent input was encoded once and mapped back to both retrieval IDs. Groups are sequences before batching. Calls are actual batched model forwards. Timings include planning, document encoding and pooling. The shared query pass took 0.083 s, 1,647 tokens and four calls.

**Cost.** The primary Content-Anchored run took 1.84 s less than Long Late (26.4%), used 22 fewer calls (29.3%) and processed 3,206 fewer unpadded tokens (1.35%). With padding, Content-Anchored processed 242,596 tokens versus 239,749 for Long Late. Sequence lengths and batching differ. A single sequential T4 run cannot establish a repeatable speedup or isolate its cause. This measures initial indexing only. Incremental refresh costs require a separate edit experiment.

**How to read the ties.** Full Late, Long Late and Sticky had the same per-query positive ranks within the cutoff, including identical misses. Relative to Full Late, the ordered Top 10 differed for nine queries with Long Late and twelve with Sticky. Their identical aggregate metrics do not imply identical representations.

**Independent on test.** It had the highest Hit@1 among the primary settings, 58 of 100. Full Late had more hits in the first ten, 95 versus 92. The descriptive Full Late minus Independent nDCG difference was +0.01204 [−0.03201, +0.05618]. The development ordering did not recur in the test point estimates. The interval includes zero and the two splits differ in size and document length.

## Matched context limits

Each row below uses the development-frozen choice for that cap. The 4,096 pair is the primary pair, counted once. Every interval resamples 100 paired source documents 10,000 times with seed 0. Each source has one query. The study requires the nDCG lower bound to exceed −0.02. None cleared it. Smaller caps are supporting comparisons and were never used to change the primary profile.

| Cap | Overlap | Docs above cap | Anchored nDCG | Long Late nDCG | Difference | 95% interval | Recall difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 512 | 7 | 0.75460 | 0.75270 | +0.00190 | [−0.02333, +0.02807] | 0.00 |
| 2,048 | 256 | 54 | 0.75276 | 0.75871 | −0.00594 | [−0.03056, +0.01923] | 0.00 |
| 1,024 | 128 | 91 | 0.74981 | 0.74772 | +0.00209 | [−0.02876, +0.03367] | −0.01 |

Only seven test documents required multiple positional windows at 4,096. The corresponding fraction in the eligible development corpus was 3,851 of 8,606 (44.7%). Consequently the primary test gives limited evidence about very long documents. The 2,048 and 1,024 comparisons exercise more boundaries and reuse the same 100 sources.

## Coverage and checks

The full published ConTEB MLDR evaluation test split yielded 100 source documents, 1,536 native chunks, 100 queries and 100 positive qrels. The common 8,192-token model limit excluded zero documents, chunks, queries or positives. Retrieval used exact normalized-vector scores over all 1,536 chunks with stable ties. All methods shared query vectors, candidate order and native chunk qrels.

| Distribution | Min | Median | p95 | Max |
|---|---:|---:|---:|---:|
| Wrapped tokens per document | 875 | 2,194 | 4,120.7 | 4,503 |
| Chunks per document | 5 | 14 | 28.05 | 33 |
| Tokens per native chunk | 1 | 166 | 240 | 506 |
| Wrapped query tokens | 8 | 16 | 23 | 28 |

The [independent audit](verification.json) reproduced all five fingerprints, checked all 1,500 rankings and 15,000 positions, and matched official metrics and paired intervals to 1e−12. Against eligible development data, exact query text hashes, document IDs and chunk IDs had zero overlap. This check does not detect semantic paraphrases. Three CUDA memory allocation warnings occurred during Full Late. It finished on T4 with 100 whole-document inputs and exactly the independently reconstructed 234,254 tokens. No fallback or truncation was observed. See [experiment guide](../README.md).

[All 15 settings](metrics.csv) · [Paired intervals](bootstrap.csv)
