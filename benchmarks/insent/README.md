# InSeNT · frozen contextual-encoder check

**With an encoder trained for contextual chunk embeddings, every contextual policy beat independent encoding, and Content-Anchored stayed slightly behind Long Late.** The released ModernColBERT + InSeNT checkpoint reproduces the ConTEB paper exactly: Full Late scored 0.90120 on MLDR held-out and 0.67667 on COVID-QA, against 90.1 and 67.7 reported. Under it, Full Late beat Independent by +0.07267 [+0.01827, +0.12942] on MLDR and +0.04670 [+0.02339, +0.07232] on COVID-QA. Content-Anchored minus Long Late was −0.01368 [−0.04460, +0.01527] on MLDR and −0.01777 [−0.03071, −0.00598] on COVID-QA. Under the same encoder, Content-Anchored re-encoded 62.8% fewer tokens per COVID-QA body edit than Long Late, against 61.1% with Jina ([update cost](#update-cost)).

This reverses the Jina result for Independent. With Jina, Independent tied Full Late on MLDR held-out and beat every contextual method on COVID-QA by about 0.11. The Content-Anchored versus Long Late comparison did not change direction. It was close to zero with Jina and is slightly negative here.

Nothing was trained or re-tuned. Every policy uses its overall-profile setting from the Jina MLDR development sweep. All intervals are descriptive. The study's −0.02 non-inferiority rule was defined for the Jina MLDR held-out comparison only.

## Encoders

| Run | Checkpoint | Revision | Size | Scoring | Policies |
|---|---|---|---|---|---|
| `colbert-insent` | `illuin-conteb/modern-colbert-insent` | `0c5c10fc` | 149M | Late interaction | All 7 |
| `colbert-base` | `lightonai/GTE-ModernColBERT-v1` (its untrained base) | `25f6f7bb` | 149M | Late interaction | Independent, Full Late |
| `bi-encoder-mean` | `illuin-conteb/modernbert-large-insent` | `e745b8d2` | 395M | Mean-pooled cosine | All 7 |
| `bi-encoder-maxsim` | `illuin-conteb/modernbert-large-insent` | `e745b8d2` | 395M | Late interaction | Main four |

Late interaction scores a chunk as the sum, over query tokens, of each token's highest cosine similarity with the chunk's tokens. The authors pad chunks with zero vectors, so each maximum is also taken against 0. This is reproduced.

## Reproduction against the paper

Paper values are from Table 2 of arXiv 2505.24782v2 (nDCG@10, ×100). Our values use each encoder's own input format and the `primary` query variant.

| Encoder | Method | MLDR held-out: ours | paper | COVID-QA: ours | paper |
|---|---|---:|---:|---:|---:|
| ModernColBERT (untrained) | Full Late | 83.6 | 84.1 | 75.9 | 75.5 |
| **ModernColBERT + InSeNT** | **Full Late** | **90.1** | **90.1** | **67.7** | **67.7** |
| ModernBERT-large + InSeNT, mean-pooled | Full Late | 71.2 | 88.7 | 36.1 | 56.0 |
| ModernBERT-large + InSeNT, late interaction | Full Late | 82.6 | 88.7 | 71.2 | 56.0 |

The untrained ModernColBERT check matches within 0.5 points. A separate spot check of the bi-encoder's untrained base, `lightonai/modernbert-embed-large`, also matched: Independent 78.0 and Full Late 78.9 on MLDR (paper 78.4 and 78.5), and 61.0 and 39.8 on COVID-QA (paper 61.7 and 40.0). That spot check was not archived. The paper's non-contextual ModernColBERT row (83.5 and 78.2) used pylate's standard encoder, with a punctuation skiplist and 300-token documents. Our Independent policy instead keeps every chunk token, so it is not compared with that row.

**The released ModernBERT-large + InSeNT checkpoint does not reproduce the paper under either scoring.** Its `training_config.yml` records `loss_type: late_interaction` and `pooling_mode: tokens`. That suggests the published weights come from a late-interaction run rather than the mean-pooled bi-encoder that Table 2 describes. Late-interaction scoring lifts every policy, but MLDR stays 6 points short and COVID-QA lands 15 points above the paper. Our input format matched the authors' code: chunk vectors agreed with a direct reimplementation of their `LongContextEmbeddingModel` at cosine ≥ 0.99993. Results were identical with batch size 1 and 16, and on MPS and CPU. These runs are kept as a documented non-reproduction and are not used for conclusions.

## Primary results: ModernColBERT + InSeNT

| Method | Setting | MLDR nDCG@10 | Recall@10 | Hit@1 | COVID-QA nDCG@10 | Recall@10 | Hit@1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Independent | Native chunk | 0.82853 | 0.94 | 0.73 | 0.62997 | 0.7984 | 0.4671 |
| Independent + Prefix | Lead ≤64 | 0.77873 | 0.95 | 0.59 | 0.66489 | 0.8128 | 0.5194 |
| **Full Late** | Whole document | **0.90120** | 0.99 | **0.80** | **0.67667** | 0.8101 | **0.5446** |
| Long Late | 4,096 · overlap 512 | **0.90120** | 0.99 | **0.80** | 0.67589 | 0.8137 | 0.5401 |
| Local Contextual | 1,024 · radius 1 | 0.88344 | 0.97 | 0.77 | 0.66388 | 0.8119 | 0.5203 |
| Sticky ID Groups | 4,096 | 0.89989 | 0.99 | 0.80 | 0.67455 | **0.8155** | 0.5365 |
| Content-Anchored | 4,096 · k 8 | 0.88753 | **1.00** | 0.77 | 0.65812 | 0.8074 | 0.5149 |

Each query has one positive chunk, so Hit@1 is the fraction of queries with nDCG@10 = 1. On MLDR, Full Late and Long Late produced identical per-query rankings, as they did with Jina, although 7 of the 100 documents exceed 4,096 tokens under Jina's tokenizer.

| Contrast | Dataset | Difference | 95% interval | Wins / ties / losses |
|---|---|---:|---:|---:|
| Content-Anchored − Long Late | MLDR held-out | −0.01368 | [−0.04460, +0.01527] | 8 / 83 / 9 |
| | COVID-QA | −0.01777 | [−0.03071, −0.00598] | 113 / 832 / 166 |
| Full Late − Independent | MLDR held-out | +0.07267 | [+0.01827, +0.12942] | 19 / 68 / 13 |
| | COVID-QA | +0.04670 | [+0.02339, +0.07232] | 274 / 663 / 174 |
| Content-Anchored − Independent | MLDR held-out | +0.05900 | [+0.00292, +0.11861] | 18 / 65 / 17 |
| | COVID-QA | +0.02815 | [+0.00596, +0.05385] | 241 / 679 / 191 |

Intervals resample source documents 10,000 times with seed 0: 100 sources on MLDR held-out and 112 on COVID-QA. Wins, ties and losses count per-query nDCG@10 changes.

### Query variants

pylate pads each ColBERT query with `[MASK]` tokens up to its query length (32 for the InSeNT checkpoint, 48 for the base). The padding is not attended to. Two variants are scored:

- **`primary`**: the padding rows are zero. This is what FlashAttention-2 returns for masked positions, and FlashAttention-2 is ModernBERT's default on CUDA.
- **`expanded`**: the padding rows keep their own outputs, as SDPA attention on this Mac returns them.

Only `primary` reproduces the paper. `expanded` scores 0.6 to 11.7 points lower for every policy and both checkpoints. It moves Content-Anchored − Long Late on MLDR to +0.00190 [−0.02790, +0.03010], with COVID-QA still negative at −0.02078. Both variants are in [metrics.csv](metrics.csv) and [bootstrap.csv](bootstrap.csv).

## Comparison with Jina

| Method | MLDR held-out: Jina | ColBERT + InSeNT | COVID-QA: Jina | ColBERT + InSeNT |
|---|---:|---:|---:|---:|
| Independent | 0.74065 | 0.82853 | **0.51634** | 0.62997 |
| Full Late | 0.75270 | **0.90120** | 0.39860 | **0.67667** |
| Long Late | 0.75270 | **0.90120** | 0.39572 | 0.67589 |
| Content-Anchored | **0.75460** | 0.88753 | 0.38978 | 0.65812 |

Jina values come from [MLDR Phase 1](../mldr/01-retrieval/README.md) and [COVID-QA transfer](../conteb-transfer/covid-qa/README.md). The COVID-QA query sets differ. Jina's 8,192-token limit excluded 3 documents and 113 queries, while both ModernBERT encoders cover all 115 documents and 1,111 queries.

The paper reports the same pattern for untrained encoders: ModernBERT-large falls from 61.7 to 40.0 on COVID-QA with late chunking. Mean-pooling a chunk after it attends to the whole document dilutes its local signal unless the encoder was trained to use the context. InSeNT training fixes this, and every contextual policy then gains from context. Content-Anchored keeps most of that gain over Independent. It loses about 0.013 to 0.019 against Full Late, Long Late and Sticky, plausibly because its anchored groups give each chunk less context than 4,096-token windows. Its case therefore rests on update cost, measured next.

## Update cost

The COVID-QA update study was repeated with ModernColBERT + InSeNT, using the same lean design as the [Jina study](../conteb-transfer/covid-qa-updates/README.md): three histories per document, each replacing one chunk at equal token length, inserting the original text under a new ID, then deleting it. All 115 documents fit the encoder, so there were 1,035 body edits per setting, against 963 over 107 documents with Jina.

| Cap | Overlap | Anchored tokens | Long Late tokens | Token saving | 95% interval, tokens per edit | Vector saving | Cheaper / same / costlier | Jina token saving |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 512 | 1,387.4 | 3,731.2 | **62.8%** | [−2,580.6, −2,107.4] | 60.5% | 927 / 79 / 29 | 61.1% |
| 2,048 | 256 | 1,155.8 | 2,790.7 | **58.6%** | [−1,784.9, −1,483.4] | 54.6% | 895 / 53 / 87 | 57.0% |
| 1,024 | 128 | 878.7 | 2,279.3 | **61.4%** | [−1,538.8, −1,262.6] | 57.7% | 870 / 17 / 148 | 60.8% |

The saving matched Jina's within two points at every cap. This is expected: which inputs an edit invalidates depends on the grouping, not the weights, and the two tokenizers count similar lengths. Intervals resample 115 source documents 10,000 times with seed 0. At 4,096, Content-Anchored also made 23.9% fewer model calls per edit and rewrote 66.7% fewer downstream vectors. As with Jina, Sticky was cheaper at 1,024 (772.1 tokens against 878.7) and costlier at 2,048 and 4,096 (1,591.6 and 2,947.9).

Every check passed. Title-only edits refreshed nothing except Independent + Prefix, and no-op edits did no work. For a length-stratified sample of 10 documents, all 3,150 updated states matched a fresh rebuild, with a largest absolute difference of 2.4 × 10⁻⁷. The rebuild check compares the mean-pooled hidden states of each chunk, before the 128-dimensional projection. Each update was timed once on Apple MPS, so timings are indicative only.

This study found and fixed a bug in the edited-document builder (`_as_document` in `scripts/pilot_anchored.py`), which dropped the `[SEP]` between chunks. Jina inputs have no separators, so the Jina studies are unaffected. A test now covers it.

[Per-setting means](updates/metrics.csv) · [Paired intervals](updates/bootstrap.csv) · [Inputs over cap](updates/cap_excess.csv) · [Run record](updates/run.json) · [Summary](updates/summary.json)

## Input formats

Every policy builds its encoder inputs exactly as in the Jina study, then applies the checkpoint's own conventions:

| | ModernBERT-large + InSeNT | ModernColBERT (+ InSeNT) |
|---|---|---|
| Document input | `[CLS] search_document: c1 [SEP] c2 [SEP] … [SEP]` | `[CLS] [D] c1 [SEP] c2 [SEP] … [SEP]` |
| Query input | `[CLS] search_query: q [SEP]` | `[CLS] [Q] q [SEP]` + `[MASK]` padding |
| Chunk output | Mean of its span, or its span's tokens | Its span's tokens, projected 768 → 128 |
| Query output | Mean of all tokens, or tokens after the first 5 rows | All rows |
| Model limit after prompt | 8,188 | 8,191 |

The prompt rows are dropped from document outputs, so spans and token counts match the Jina study. `[SEP]` sits between chunks and never inside a span. There is no skiplist. One difference from the authors remains: their first chunk of each ColBERT input also includes the `[CLS]` and `[D]` rows. Despite this, our ColBERT Full Late token vectors agreed with a direct reimplementation of the authors' procedure at cosine ≥ 0.9999997.

**The token caps are soft for these encoders.** The group planners count chunk tokens and the `[CLS]` and final `[SEP]`, but not the `[SEP]` between chunks or the `[D]` / `search_document:` prompt. A grouped input can therefore exceed its cap by up to one token per chunk boundary, plus the prompt. The retrieval runs above used these groups, and so did the update study. There, refreshed inputs went over their cap in at most 2% of edit events per setting, all for Sticky or Content-Anchored, by at most 27 tokens at 4,096 and 12 at 2,048 or 1,024 ([details](updates/cap_excess.csv); these counts include separators but not the prompt token). No input came near the model's limit. Full Late, Long Late, Local Contextual and the independent policies never exceeded their caps.

The late-interaction runners keep each span's tokens by replacing the pooling step while a policy encodes. The replacement returns rows that carry the span index through each policy's selection and normalization. For the bi-encoder, the captured spans' means reproduced the mean-pooled run's vector hashes exactly for all eight settings.

## Training-data overlap

The paper trains InSeNT on the MLDR training split, NarrativeQA, SQuAD and synthetic queries. That training split largely overlaps the MLDR development set used to select the settings here. MLDR held-out is the ConTEB test split, which the paper also evaluates on. COVID-QA was not used in training.

## Coverage and provenance

| | MLDR held-out | COVID-QA |
|---|---:|---:|
| Source | `illuin-conteb/mldr-conteb-eval` `test` at `c92e3959` | `illuin-conteb/covid-qa` `train` at `df937382` |
| Documents | 100 | 115 |
| Native chunks | 1,536 | 3,351 |
| Queries | 100 | 1,111 |
| Query source documents | 100 | 112 |

No document exceeded either encoder's limit, so nothing was excluded. Retrieval scored all chunks exactly. All runs used Apple MPS, float32, Python 3.11.17, torch 2.15.0 and transformers 4.57.6, from `6a8586a` plus uncommitted InSeNT changes. Each run's [run.json](runs/) records its dataset fingerprints, encoder revisions and tokenizer hash, input format, selected settings and SHA-256 hashes of every source file. Encode seconds come from one laptop run per setting and are only a rough indication.

The `bi-encoder-mean` runs record an older hash of `latechunk/encoding.py`. A later fix changed only the Jina loading branch, which this checkpoint does not use. The `bi-encoder-maxsim` runs used the current file and reproduced those runs' vector hashes exactly. The first ColBERT run stopped at a too-strict check when Local Contextual left context spans unused. It was rerun from scratch after the fix, and its overlapping settings were identical.

## Reproduce

```
python scripts/prepare_conteb.py --repo illuin-conteb/mldr-conteb-eval \
    --revision c92e395930e9d765306aaec76da607c0f1e0835a --source-split test \
    --dataset conteb-mldr --split test --out results/insent/mldr-test.json
python scripts/prepare_conteb.py --repo illuin-conteb/covid-qa \
    --revision df9373821efad895edf07b50a31ecd652b679b93 --source-split train \
    --dataset conteb-covid-qa --split test --out results/insent/covid-qa.json

# ModernColBERT + InSeNT, all seven policies (repeat with covid-qa)
python scripts/run_colbert_insent.py --model modern-colbert-insent --native results/insent/mldr-test.json \
    --out-dir results/colbert-insent/modern-colbert-insent/mldr-heldout \
    --policies naive naive_prefix late long_late local_contextual sticky content_anchored
# Untrained base, reproduction check
python scripts/run_colbert_insent.py --model gte-moderncolbert --native results/insent/mldr-test.json \
    --out-dir results/colbert-insent/gte-moderncolbert/mldr-heldout --policies naive late
# ModernBERT-large + InSeNT, mean-pooled and late interaction
python scripts/run_insent_check.py --native results/insent/mldr-test.json --out-dir results/insent/mldr-heldout \
    --policies naive naive_prefix late long_late local_contextual sticky content_anchored
python scripts/run_insent_maxsim.py --native results/insent/mldr-test.json --mean-run results/insent/mldr-heldout \
    --out-dir results/insent-maxsim/mldr-heldout
# ModernColBERT + InSeNT update cost on COVID-QA
python scripts/run_colbert_updates.py --native results/insent/covid-qa.json \
    --out-dir results/colbert-insent-updates/covid-qa
```

The runners read their settings from [the MLDR development summary](../mldr/development/comparison.json). They save each setting as it finishes and resume after an interruption. Per-query rankings stay in `results/` and are not copied here.

[All settings](metrics.csv) · [Paired intervals](bootstrap.csv) · [Run records](runs/) · [Update cost](updates/)
