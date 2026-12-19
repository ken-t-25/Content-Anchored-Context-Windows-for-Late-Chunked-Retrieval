# Selective use of context on MLDR development

This is an exploratory follow-up to the fixed 2 to 1 rank fusion replay. Only the ConTEB MLDR train export is used. All encoder work in the recorded run used a single Colab T4. The main experiment never sends official answers or source labels to the GPU. The separate eight-query smoke check uses disjoint labelled fit and evaluation panels.

## Reproduction

Use the archive rooted at `results/research-integration/mldr-development` including the original data index, token file and December 6 per-query results. Preparation verifies their SHA-256 digests and common fingerprints. Run from the repository root. Keep this run's output directory intact. For a fresh rerun change OUT in prepare.py to a new directory under results/research-integration.

```sh
python -B benchmarks/mldr/selective/colab_validation/test_validation.py
python -B benchmarks/mldr/selective/colab_validation/prepare.py gaps
python -B benchmarks/mldr/selective/colab_validation/prepare.py neighbors
```

Run the two packages independently in clean directories on a GPU, in the order above. Verify package checksums before extraction. Each includes only the project dependencies, project runner and necessary training inputs. Use PyTorch with CUDA on Colab. The small, independent algorithm check uses [these instructions](../../../../SELECTIVE.md).

```sh
python -m pip install transformers==4.57.0 huggingface-hub==0.35.3 einops filelock
export USE_TF=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1
python -u gaps.py
# Switch to the second extracted package before running the next command.
python -u neighbors.py
```

The notebook uses a fresh directory for each stage and downloads zipped JSON files. Return gaps.json to OUT/gaps, the sixteen block files and run.json to OUT/neighbors, and the smoke JSONs to OUT/smoke. The half-run snapshot may be retained under OUT/half. Compare SHA-256 values with the notebook output. A resumed neighbors.py run reuses finished blocks after checking IDs and seeds. Use identical code, inputs and hardware for this operation. Reconstructing the independent scores is required again on a fresh runtime.

```sh
python -B benchmarks/mldr/selective/colab_validation/analyze.py --neighbors
python -B benchmarks/mldr/selective/colab_validation/diagnose.py
python -B benchmarks/mldr/selective/colab_validation/attribution.py
```

## Analysis plan and scope

* Sort sources by SHA-256 of `gap-gate-v1/` plus the source ID. Each source has one query. The first 256 set the empirical 25th percentile of the cosine difference between the first and second Independent hits. Use no relevance labels to calibrate. The next 1,024 form a nested sample of the remaining 8,350. These two panels overlap.
* Keep the full-corpus Independent seeds fixed. Compute the gated ranking when the difference is at or below the threshold. Otherwise keep Independent. Combine top tens using 2/(1 + independent rank) + 1/(1 + context rank). Start ranks at one, assign zero for absence, break ties by the independent then contextual rank.
* Compare full-corpus archived context rankings with a single-index alternative on the nested sample. Expand only to immediate neighbors of the original ten seeds. Local windows include up to one neighbor on each side of each candidate. Pool only the original target. A second neighbor can be context while remaining outside the candidate set. Reuse the project's window selection and pooling. The pair control uses the directional gain formula with weight one. The 1,024-token cap and native boundaries are fixed.
* Report native chunk metrics and paired 95% percentile intervals using 10,000 source resamples with seed zero. Intervals condition on the calibration sample and the chosen rule. They do not correct for multiple exploratory comparisons. The same-budget random reference is the expected effect of a uniform subset, conditional on the observed activation fraction.
* Run the candidate stage for every sampled query to observe the counterfactual of enabling context everywhere. Timing for selective use masks the measured per-query work of disabled queries to zero. It excludes index construction, first-stage retrieval, query embedding, loading and final fusion. No claim about end-to-end latency or index savings follows from a replay of two archived indexes.
* The last script is a post hoc control. It reuses saved local scores for the original ten and compares fusion on those ten with fusion after expansion. The hit transitions and the fixed-ten contrast are two different decompositions.
