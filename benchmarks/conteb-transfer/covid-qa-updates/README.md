# ConTEB COVID-QA · incremental update cost

**Content-Anchored re-encoded 61.1% fewer tokens per body edit than Long Late on COVID-QA.** The difference was −2,274.6 tokens per edit, with a source-paired 95% interval of [−2,512.1, −2,038.5]. Content-Anchored also rewrote 58.9% fewer vectors. On MLDR held-out ([Phase 2](../../mldr/02-updates/README.md)) the matched saving was 49.3%. COVID-QA documents are about twice as long, and the saving rose at every cap.

**This run measures cost and update correctness, not retrieval quality.** On the original COVID-QA corpus, [the transfer evaluation](../covid-qa/README.md) found Independent best: 0.516 nDCG@10, against 0.390–0.409 for every contextual method. Independent is also the cheapest policy to update. The savings below rank Content-Anchored among the contextual methods only.

## Cost per body edit

The edit design and settings follow Phase 2. Each of 107 documents contributed three histories, starting at its first, middle and last chunk. Each history replaced one chunk at equal token length, inserted the original text under a new ID immediately afterwards, then deleted that ID. That makes 963 body edits per setting. All settings are the MLDR development selections, and COVID-QA was not used to tune anything.

| Policy | Setting | Tokens | Vectors rewritten | Downstream rewrites | Calls | Time (indicative) |
|---|---|---:|---:|---:|---:|---:|
| Independent | Native chunk | 99.7 | 0.67 | 0.00 | 0.67 | 6 ms |
| Independent + Prefix | Lead ≤64 | 816.6 | 3.63 | 2.96 | 0.80 | 24 ms |
| Local Contextual | 1,024 · radius 1 | 973.4 | 2.22 | 0.67 | 1.00 | 34 ms |
| **Content-Anchored** | **4,096 · k 8** | **1,450.2** | **8.95** | **4.30** | **1.00** | **69 ms** |
| Sticky ID Groups | 4,096 | 2,974.9 | 18.50 | 8.79 | 1.10 | 187 ms |
| Long Late | 4,096 · overlap 512 | 3,724.9 | 21.79 | 12.03 | 1.29 | 239 ms |
| Full Late | Whole document | 4,524.0 | 28.01 | 13.26 | 1.00 | 458 ms |

Values are means over the 963 body edits. *Tokens* counts unpadded encoder input that the update actually recomputed. *Downstream rewrites* counts rewritten vectors located after the edited chunk, or after the inserted chunk for insertions. This is simpler than Phase 2's resynchronization measure and not directly comparable with it. Deleting the inserted ID also removed one vector per history for every policy. Removals are counted separately from rewrites.

**Timing is indicative only.** Each update ran once, timed on Apple MPS on a laptop. Phase 2 averaged two warm trials on a Colab T4. The milliseconds above cannot be compared with Phase 2. Token, vector and call counts are deterministic and comparable.

## Content-Anchored minus Long Late

Each cap uses the development-frozen choice for that cap. Intervals resample 107 source documents 10,000 times with seed 0, keeping each source's nine edits together.

| Cap | Overlap | Anchored tokens | Long Late tokens | Token saving | 95% interval, tokens per edit | Vector saving | Cheaper / same / costlier | MLDR token saving |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 512 | 1,450.2 | 3,724.9 | **61.1%** | [−2,512.1, −2,038.5] | 58.9% | 850 / 78 / 35 | 49.3% |
| 2,048 | 256 | 1,198.6 | 2,785.2 | **57.0%** | [−1,744.4, −1,426.4] | 53.2% | 815 / 51 / 97 | 44.6% |
| 1,024 | 128 | 892.0 | 2,272.8 | **60.8%** | [−1,521.1, −1,241.1] | 56.8% | 806 / 16 / 141 | 44.6% |

All intervals for tokens, vectors, calls and downstream rewrites lie below zero. At 4,096, Content-Anchored also made 0.29 fewer model calls per edit (22.3%) and rewrote 7.7 fewer downstream vectors (64.2%). [All paired intervals](bootstrap.csv)

**Sticky is cheaper at 1,024.** There, Sticky averaged 756.9 tokens against 892.0 for Content-Anchored, matching the Phase 2 pattern. At 2,048 and 4,096 Content-Anchored used 24.6% and 51.3% fewer tokens than Sticky. Sticky also keeps a grouping map that depends on edit history.

## Where the savings came from

| Subgroup at 4,096 | Sources | Anchored tokens | Long Late tokens | Saving |
|---|---:|---:|---:|---:|
| Source over 4,096 wrapped tokens | 64 | 1,555.4 | 4,507.5 | 65.5% |
| Source within 4,096 | 43 | 1,293.7 | 2,560.0 | 49.5% |
| Source with an original anchor | 100 | 1,418.1 | 3,846.1 | 63.1% |
| Source with no original anchor | 7 | 1,909.4 | 1,992.3 | 4.2% |
| Early edits | 107 | 1,413.6 | 4,408.4 | 67.9% |
| Middle edits | 107 | 1,975.2 | 4,420.4 | 55.3% |
| Late edits | 107 | 961.8 | 2,345.9 | 59.0% |

**Long documents drive the larger saving.** Documents that fit in one 4,096 window saved 49.5%, close to MLDR's 49.3%. MLDR held-out had only 7 documents over 4,096. COVID-QA has 64, and those saved 65.5%. When an edit shifts later positional windows, Long Late re-encodes each of them. Content-Anchored groups resynchronize at the next unchanged anchor.

**Anchors are necessary.** The 7 documents with no anchor at k = 8 saved only 4.2%, close to MLDR's 5.1% for anchor-free documents. Middle edits cost Content-Anchored the most, as on MLDR. These subgroups overlap and differ in length and structure. [Subgroups at every cap](subgroups.csv)

## Correctness

- **No-ops.** All 14,445 no-op updates made zero encoder calls, refreshed zero tokens and wrote or removed zero vectors.
- **Every update** passed the retrieval-ID check, the Sticky content check, and a check that Content-Anchored's grouping equals a fresh grouping of the edited text. A forward-pass audit confirmed that recorded tokens, cache reuse and vector writes matched the actual encoder inputs.
- **Rebuild agreement on a sample.** Ten documents, spread evenly by length and including the shortest and the longest, were checked against a fresh rebuild after every update. All 3,150 such updates agreed. The maximum absolute difference was 1.56 × 10⁻⁷ (absolute tolerance 10⁻⁶, relative 10⁻⁵). The other 97 documents were not rebuild-checked. This is the main difference from Phase 2, which rebuilt after every update.
- **The counts are reproducible.** An earlier run was stopped after 44 documents because of memory pressure. Its 13,860 updates matched this run exactly in tokens, calls, vector IDs and groups.
- **Shared prefix control.** One title-prefix change per history invalidated every Independent + Prefix vector: 8,883 rewrites and 2,020,707 tokens in total. The other six settings needed no work. This control is outside the body-edit averages.

## Coverage and provenance

The source is the same COVID-QA export as [the transfer evaluation](../covid-qa/README.md): 112 eligible documents and 3,203 chunks. Five documents were excluded from editing because an edited snapshot would exceed the 8,192-token model limit, leaving 107 documents and 2,961 chunks. Wrapped lengths ranged from 660 to 7,907 tokens, with a median of 4,759.

The encoder is `jinaai/jina-embeddings-v2-small-en`, pinned to the MLDR development summary. The runtime was Python 3.11.17, torch 2.15.0 and transformers 4.57.6. [run.json](run.json) records the dataset fingerprints, the settings, the verification sample and SHA-256 hashes of every source file. The results here come from a run at `c0eb8ca`, before the runner and its small changes to the Phase 2 update code were committed. The runners, then named `run_conteb_updates.py` and `run_conteb_transfer.py`, were later renamed `scripts/run_covid_qa_updates.py` and `scripts/run_covid_qa_transfer.py`, and the encoder gained options for the InSeNT check that leave the Jina path unchanged. The study was then rerun with the renamed runners at `6a8586a` plus those encoder changes. All 107 documents' update records (refreshed groups and input tokens, encoder calls, rewritten and removed vectors, changed and removed IDs, padded tokens and group maps) and every check were identical; only wall-clock timings differed. `sources` and `project_revision` in [run.json](run.json) record that rerun, so the hashes match the current code. Every other field, and all results in this folder including timings, are from the original run. Because `run_identity` in [summary.json](summary.json) fingerprints the original `run.json`, it no longer matches the updated file.

## Reproduce

```
python scripts/run_covid_qa_updates.py --native results/conteb-transfer/covid-qa.json \
    --out-dir results/conteb-transfer/covid-qa-updates --device mps
```

The run took 53 minutes on an Apple laptop GPU. It saves each document as it finishes and resumes after an interruption. It also clears the GPU memory cache after each document. Without that step, an earlier attempt grew to 22 GB and swapped. Per-document results (69 MB) stay in `results/` and are not copied here.

[Summary metrics](metrics.csv) · [Paired intervals](bootstrap.csv) · [Subgroups](subgroups.csv) · [Full summary](summary.json)
