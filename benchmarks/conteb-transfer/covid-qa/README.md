# ConTEB COVID-QA · cross-dataset transfer

**Independent chunk encoding beat every contextual method on COVID-QA.** It scored 0.51634 chunk nDCG@10. Every whole-document or grouped method fell between 0.38978 and 0.40908, roughly 0.11 to 0.13 lower. Independent + Prefix scored 0.45148, between the two groups. All settings came unchanged from the MLDR development selection. COVID-QA was never used to tune anything.

Among the contextual methods the spread was 0.019 nDCG. Content-Anchored minus Long Late was −0.00594 [−0.02318, +0.01332] in the primary profile. These transfer intervals are descriptive. The study's −0.02 non-inferiority decision rule applies to MLDR held-out only.

## Primary results

The primary profile uses the overall development selection for each method. Content-Anchored uses k = 8 with no prefix at a 4,096 cap. Long Late uses a 512-token overlap at 4,096. COVID-QA has no titles, so Independent + Prefix prepends up to 64 tokens from the first chunk. Only the target span contributes to each pooled vector.

| Method | Setting | nDCG@10 | Recall@10 | Hit@1 | Encode s | Input tokens | Calls | Groups |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Independent** | **Native chunk** | **0.51634** | **0.6543** | **0.3918** | 10.4 | 524,928 | 200 | 3,200 |
| Independent + Prefix | Lead ≤64 | 0.45148 | 0.5922 | 0.3246 | 15.7 | 729,796 | 201 | 3,201 |
| Full Late | Whole document | 0.39860 | 0.5621 | 0.2565 | 136.1 | 519,072 | 100 | 112 |
| Long Late | 4,096 · overlap 512 | 0.39572 | 0.5601 | 0.2525 | 246.4 | 558,136 | 176 | 188 |
| Local Contextual | 1,024 · radius 1 | 0.40908 | 0.5812 | 0.2505 | 335.9 | 1,532,579 | 206 | 3,203 |
| Sticky ID Groups | 4,096 | 0.39225 | 0.5581 | 0.2485 | 176.6 | 519,214 | 140 | 183 |
| Content-Anchored | 4,096 · k 8 | 0.38978 | 0.5571 | 0.2375 | 399.6 | 519,866 | 134 | 509 |

Each query has one positive chunk, so Hit@1 is the fraction of queries with nDCG@10 = 1. Independent encoded 3,200 groups for 3,203 chunks because repeated chunk inputs were encoded once and mapped back to every ID. The shared query pass took 1.10 s, 14,850 tokens and 32 calls.

**Timing.** The run used Apple MPS on a laptop, one setting after another. Times varied widely between settings with similar token counts. For example, the three Local Contextual runs encoded identical inputs in 336 s, 420 s and 539 s. Treat encode seconds as a rough indication only. Input tokens, calls and groups are deterministic.

## Matched context limits

Each row uses the development-frozen choice for that cap. Every interval resamples 109 paired source documents 10,000 times with seed 0. Wins, ties and losses count per-query nDCG@10 changes across 998 queries.

| Cap | Overlap | Anchored nDCG | Long Late nDCG | Difference | 95% interval | Wins / ties / losses | Recall difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 512 | 0.38978 | 0.39572 | −0.00594 | [−0.02318, +0.01332] | 123 / 701 / 174 | −0.00301 |
| 2,048 | 256 | 0.39038 | 0.39193 | −0.00155 | [−0.01501, +0.01404] | 136 / 691 / 171 | +0.00301 |
| 1,024 | 128 | 0.40066 | 0.39501 | +0.00565 | [−0.01157, +0.02435] | 149 / 679 / 170 | +0.01804 |

At 2,048 and 1,024 the lower bound stays above −0.02, but at 4,096 it falls just below. Content-Anchored had more per-query losses than wins against Long Late at every cap.

Local Contextual selected the same radius-1 setting at every cap. Its neighbour windows never reach 1,024 tokens, so the three runs produced identical vectors.

## Interpretation

COVID-QA questions are short and usually answered by a single local passage in a long scientific article. Here, mean-pooling a chunk after it attends to the whole document appears to dilute its local signal. This held for both global (Full Late, Long Late) and grouped (Sticky, Content-Anchored) context. Even the limited 64-token prefix lowered nDCG@10 by 0.065. On MLDR held-out, Full Late scored above Independent (0.75270 vs 0.74065). So the benefit of late chunking depends on the dataset and did not transfer to COVID-QA.

## Coverage and provenance

The source is the ConTEB `illuin-conteb/covid-qa` dataset at revision `df9373821efad895edf07b50a31ecd652b679b93`. Upstream it is published as the `train` split; this study uses it as a test split.

| | Source | Eligible |
|---|---:|---:|
| Documents | 115 | 112 |
| Native chunks | 3,351 | 3,203 |
| Queries / positive qrels | 1,111 | 998 |
| Query source documents | | 109 |

Three documents exceeded the 8,192-token model limit for Full Late, at 8,402, 8,598 and 8,903 wrapped tokens. They were excluded for every method. Their 113 queries were dropped. Retrieval used exact normalized-vector scores over all 3,203 eligible chunks.

The encoder is `jinaai/jina-embeddings-v2-small-en` at model revision `44e7d1d6`. The runner refuses to start if the loaded encoder differs from the one pinned in the development summary. [run.json](run.json) records the source and content fingerprints, the selected settings for each profile and SHA-256 hashes of every source file. The runtime was Python 3.11.17, torch 2.15.0 and transformers 4.57.6. The results here come from a run at `d0f6ac0` with the runner, then named `run_conteb_transfer.py`, not yet committed. The runner was later renamed `scripts/run_covid_qa_transfer.py`, and the encoder gained options for the InSeNT check that leave the Jina path unchanged. The experiment was then rerun with the renamed runner at `6a8586a` plus those encoder changes. Every variant's vector hashes, query vector hash, token and call counts, nDCG@10, Recall@10 and per-query rankings were identical; only timings differed. `sources` and `project_revision` in [run.json](run.json) record that rerun, so the hashes match the current code. Every other field, and all results in this folder, are from the original run. Because `run_identity` in [comparison.json](comparison.json) fingerprints the original `run.json`, it no longer matches the updated file.

No development-query leakage check was run, because COVID-QA shares no documents or queries with MLDR.

## Reproduce

```
python scripts/prepare_conteb.py --repo illuin-conteb/covid-qa \
    --revision df9373821efad895edf07b50a31ecd652b679b93 --source-split train \
    --dataset conteb-covid-qa --split test --out results/conteb-transfer/covid-qa.json
python scripts/run_covid_qa_transfer.py --native results/conteb-transfer/covid-qa.json \
    --out-dir results/conteb-transfer/covid-qa --device mps
```

The runner reads its settings from [the MLDR development summary](../../mldr/development/comparison.json). It saves each setting as it finishes and resumes after an interruption. Per-query rankings (about 9 MB) stay in `results/` and are not copied here.

[All 15 settings](metrics.csv) · [Paired intervals](bootstrap.csv) · [Full comparison](comparison.json)
