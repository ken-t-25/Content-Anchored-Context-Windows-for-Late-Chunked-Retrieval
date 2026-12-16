# Selective context on MLDR train

These experiments add a query-time reranker and an index-time grouping rule. Each can be used alone. Both preserve native retrieval chunks, IDs, document order, pooling spans and chunk-level qrels. The seven original study methods retain their existing behavior.

## Idea 1 · Rerank adjacent chunks

[DirectionalIndex](latechunk/directional.py) keeps one independent embedding per chunk. Each of the top ten independent hits can supply context to its immediate neighbors within the same document. Expansion stops after one step. Each eligible pair is encoded once in document order and pooled into two normalized vectors, even when both directions are requested.

Let `s(x)` be the original query similarity and `Δx` the change in that similarity when the pair is encoded jointly. For seed A and target B, the proposed score is

```text
gain(A → B) = max(0, ΔB − max(0, ΔA))
score(B)    = s(B) + weight × max over incoming A of gain(A → B)
```

A shared improvement is discounted. A decrease in A's score gives B no extra credit. A target can receive only the best bonus. Donors always use their original scores. An empty set of valid donors gives zero bonus. The default weight is 1.0.

All five scoring rules use the same candidate IDs and tie order.

| Rule | Target score with an eligible donor |
| --- | --- |
| `naive` | Original independent score. The runner checks that the top ten are unchanged. |
| `neighbor_score` | Add 0.5 times the positive part of the donor's independent score advantage. |
| `joint` | Use the best joint target score, including decreases. |
| `positive_gain` | Add the best positive target gain times the weight. |
| `directional` | Discount the donor's gain as defined above. |

Pairs exceeding the cap including special tokens are counted and skipped. Candidates remain eligible on their independent scores. The optional LRU cache stores pooled rows by exact ordered tokens and spans within the current encoder and tokenizer identity. `refresh` takes the complete ordered document snapshot, reuses unchanged independent inputs and rebuilds adjacency. A change in order can require restacking the matrix. Refresh counters measure logical vector changes. Pair work triggered by a subsequent query is recorded separately.

## Idea 2 · Adapt stable group boundaries

[BoundaryRule](latechunk/dependency.py) predicts dependency in both directions across each boundary using ten local features, including an intercept, direction, pronouns, connectives, continuation, headings, length and word overlap. Let D be the larger of the two logistic predictions. The default threshold is

```text
p(cut) = 0.025 + (0.225 − 0.025) × (1 − D)
```

Consecutive chunks with a high predicted dependency are more likely to stay together. Compare the threshold to a reproducible 64-bit BLAKE2b hash of the left chunk text, with seed zero by default. This makes each voluntary cut independent of the document offset. Capacity can still force cuts and propagate changes. A single chunk above the group cap can stand alone if it fits the model. No chunk is truncated.

The controls are the study's `content_anchored` with k=8 and no prefix, `constant` using the same threshold algorithm at 1/8, and `local_contextual` with radius one. The `dependency_rule` weights are hand-set. The cut bounds, weights and seed are initial choices. Group sizes and token costs can vary across rules.

With a separate fit panel, [train_rule](latechunk/selective.py) learns `dependency_learned` via L2-regularized logistic regression. Each labeled fit chunk is paired with its immediate eligible neighbors. A positive example requires the labeled target's directional gain to exceed 1e-6. This proxy measures an increase in relative similarity. Ranking improvements and edit costs must be evaluated separately. Fitting requires both classes. The saved `learner.json` contains the fitted rule and sample counts. At indexing time, the predictor uses only the two texts and their direction. The runner rejects overlap in source, chunk or query IDs and normalized query text across the prepared panels.

`DependencyGroups` uses the working tree's `AnchoredGroups._groups` hook and existing exact refresh cache. Keep that hook when moving the code to an older checkout. It is included in the portable bundle.

## Reproduce the small check

See the [preflight results](benchmarks/mldr/selective/README.md) for the archived-rank replay and tokenizer checks. GPU retrieval results for these new methods are pending.

Use Python 3.11 with the project's PyTorch and Transformers dependencies. Run from the repository root. Each run or bundle output directory must be new. The packer expects the original Windows train export and prepared data index, including their exact byte digests. A fresh Windows checkout can recreate them with the pinned tokenizer already cached. Skip these preparation commands when the files already exist.

```powershell
python scripts/prepare_conteb.py --repo illuin-conteb/mldr-conteb-train --revision b2748b9afe9949898cf477563d76b46d4539c3ea --source-split train --dataset conteb-mldr --split train --out results/research-integration/mldr-smoke/mldr-train-source.json
python scripts/sample_mldr_train.py --source results/research-integration/mldr-smoke/mldr-train-source.json --out-dir results/research-integration/mldr-smoke
python scripts/run_mldr_development.py --native results/research-integration/mldr-smoke/mldr-train-source.json --out-dir results/research-integration/mldr-development --prepare-only
```

Build the matching notebook and input archive locally. Both files are run-specific and the archive contains raw training text.

```sh
python -m pytest -q -p no:cacheprovider tests
python scripts/pack_selective_smoke.py --out-dir output/selective-new
```

The packer reads the local MLDR train archive under `results/research-integration`. It checks the source and index hashes and samples 128 disjoint fit sources by SHA-256 order with the prefix `selective-fit-v1/`. Eligible sources contain at least three chunks and 1,024 to 4,096 wrapped tokens. The evaluation panel comes from the original MLDR train smoke export. No test data is required.

The generated notebook accepts its matching `selective-input.zip` in a GPU runtime. It checks the digest, installs dependencies and runs the smoke comparison. The notebook offers a download of completed JSON files when the runner exits, including partial outputs on a catchable failure. Abrupt runtime loss can still lose unsaved work. The bundle includes source code and two native train panels. Model weights are loaded separately.

Equivalent commands from the extracted ZIP directory follow. The first runs only tokenization and grouping. The second requires CUDA and runs the real Jina encoder.

```sh
python scripts/run_selective.py --native smoke-train.json --fit-native fit-train.json --out-dir plan --plan-only
python scripts/run_selective.py --native smoke-train.json --fit-native fit-train.json --out-dir results --check-edits
```

The runner pins `jinaai/jina-embeddings-v2-small-en` at `44e7d1d6caec8c883c2d4b207588504d519788d0`. Defaults include a 1,024-token cap, batch size 4, query batch size 16 and capacity for 4,096 pair layouts. Omitting `--fit-native` skips the learned rule.

## Interpret the output

- `run.json` records configuration, coverage, exclusions and fingerprints. A planning run adds `plan.json` with group layouts and eligible fit-pair counts.
- `rerank.json` records candidate IDs, scores, top tens and pair work. Its timings cover all five scoring rules together. Candidate hit rate counts positives anywhere in the expanded set. It cannot be interpreted as final Recall@10.
- `local_contextual.json` and the grouping JSON files contain rankings and build times. Each grouping file records the partition. `mean_context_per_chunk` counts the full wrapped input seen by each target.
- `edits.json` checks one queried document with at least three chunks through a no-op, replacement, insertion, deletion and restoration using copied text. Each step compares incremental state to a fresh rebuild. A no-op refresh must cost zero encoder calls and vector writes. The edited snapshots receive no relevance metrics.
- `summary.json` marks a completed evaluation. It reports official nDCG@10, Recall@10 and selected paired differences using 5,000 source-document bootstrap replicates with seed zero. Eight eligible evaluation queries suffice for checking the pipeline only. They cannot establish an advantage.
