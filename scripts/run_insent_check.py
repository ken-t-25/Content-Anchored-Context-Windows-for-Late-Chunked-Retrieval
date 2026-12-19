"""Frozen InSeNT check: rerun the primary (overall) policy settings with a stronger contextual encoder.

The proposal (section 5.3) evaluates a frozen InSeNT checkpoint on selected configurations to test whether
conclusions survive a stronger contextual encoder. Nothing is trained or re-tuned. Settings are the MLDR
development selections made with Jina, read from benchmarks/mldr/development/comparison.json.

The checkpoint is illuin-conteb/modernbert-large-insent (ModernBERT-large, 8,192 tokens, mean pooling).
Its own input format is reproduced, following the authors' LongContextEmbeddingModel with add_prefix=True:
  documents  [CLS] search_document: chunk_1 [SEP] chunk_2 [SEP] ... chunk_n [SEP]
             Each chunk is mean-pooled over its own tokens, excluding the prompt and separators.
  queries    "search_query: " + query, mean-pooled over all tokens.
Every study policy keeps its own grouping, so separators and the prompt appear in every encoder input.

Policies run in the order given and are checkpointed one setting at a time. The run identity does not
depend on --policies, so a later invocation with more policies reuses finished settings.

Example (main four first, then the rest into the same directory):
  python scripts/run_insent_check.py --native results/insent/mldr-test.json --out-dir results/insent/mldr-heldout
  python scripts/run_insent_check.py --native results/insent/mldr-test.json --out-dir results/insent/mldr-heldout \
      --policies naive_prefix local_contextual sticky
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latechunk.development_checkpoint import MeasuredForwards  # noqa: E402
from latechunk.development_data import atomic_json, read_json, sha256_file  # noqa: E402
from latechunk.encoding import Encoder, pick_device  # noqa: E402
from latechunk.study_data import fingerprint, load_native, prepare_native  # noqa: E402
from latechunk.study_experiment import (  # noqa: E402
    POLICIES, encoder_provenance, runtime_provenance, source_paired_bootstrap,
)
from scripts.run_covid_qa_transfer import DEVELOPMENT_SUMMARY, PROJECT, plan_from_summary  # noqa: E402
from scripts.run_mldr_heldout import ATTENTION_CELLS, METRICS, RESAMPLES, TEST_SOURCE, evaluate  # noqa: E402

MODEL = "illuin-conteb/modernbert-large-insent"
MODEL_REVISION = "e745b8d2a9a5e3817b3afb3750ee6fda15140d39"
QUERY_PROMPT = "search_query: "
DOCUMENT_PROMPT = "search_document:"
MAIN_POLICIES = ("naive", "late", "long_late", "content_anchored")
PROFILE = "overall"
CONTRASTS = (("content_anchored", "long_late"), ("late", "naive"), ("content_anchored", "naive"))


def check_dataset(dataset, source: dict) -> None:
    if dataset.level != "chunk":
        raise ValueError("The InSeNT check requires native chunk-level relevance labels")
    if dataset.split.lower() != "test":
        raise ValueError("Export the evaluation dataset with --split test")
    if dataset.dataset == "conteb-mldr" and source != TEST_SOURCE:
        raise ValueError("For MLDR, use only the pinned held-out evaluation export, never development data")
    if not dataset.queries or not dataset.documents:
        raise ValueError("Empty evaluation after applying shared eligibility")


def compare(selection: dict, results: dict) -> dict:
    """Descriptive paired contrasts among the policies finished so far."""
    keys = {policy: choice["variant_id"] for policy, choice in selection.items() if choice["variant_id"] in results}
    contrasts = {}
    for a, b in CONTRASTS:
        if a in keys and b in keys:
            contrasts[f"{a}_minus_{b}"] = {
                metric: source_paired_bootstrap(results[keys[a]]["per_query"], results[keys[b]]["per_query"],
                                                metric, replicates=RESAMPLES, seed=0)
                for metric in METRICS
            }
    return {"methods": keys, "source_paired_bootstrap": contrasts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--native", type=Path, required=True, help="prepare_conteb.py export with --split test")
    parser.add_argument("--summary", type=Path, default=DEVELOPMENT_SUMMARY, help="MLDR development comparison.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(MAIN_POLICIES))
    parser.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    parser.add_argument("--limit-docs", type=int, help="Smoke/timing run on the first N documents only")
    args = parser.parse_args()
    output = args.out_dir

    summary = read_json(args.summary)
    profiles, variants = plan_from_summary(summary)
    selection = profiles[PROFILE]
    requested = {selection[p]["variant_id"]: variants[selection[p]["variant_id"]] for p in args.policies}
    development_encoder = summary["provenance"]["encoder"]
    device = args.device or pick_device()
    torch.manual_seed(0)
    encoder = Encoder(MODEL, device=device, max_length=development_encoder["max_length"],
                      model_revision=MODEL_REVISION, trust_remote_code=False, query_prompt=QUERY_PROMPT,
                      document_prompt=DOCUMENT_PROMPT, chunk_separator=True)
    if encoder.model.dtype != torch.float32:
        raise ValueError("Expected float32 inference")
    for _, config in requested.values():
        config.validate(encoder.max_length)
    native_source = read_json(args.native)["source"]
    dataset = prepare_native(encoder, load_native(args.native), limit_docs=args.limit_docs)
    check_dataset(dataset, native_source)

    run_info = {
        "phase": "insent-check",
        "scope": "smoke" if args.limit_docs is not None else "evaluation",
        "profile": PROFILE,
        "source": native_source,
        "dataset": dataset.dataset,
        "evaluation_level": dataset.level,
        "coverage": dataset.coverage,
        "fingerprints": dataset.fingerprints,
        "development_selection": {
            "summary": str(args.summary.resolve().relative_to(PROJECT)) if args.summary.resolve().is_relative_to(PROJECT) else str(args.summary),
            "selection_encoder": development_encoder,
            "profile": selection,
            "note": "Settings were selected with Jina on MLDR development data and are reused unchanged.",
        },
        "sources": {
            path.name: sha256_file(path)
            for path in [*sorted((PROJECT / "latechunk").glob("*.py")), Path(__file__).resolve(),
                         PROJECT / "scripts/run_covid_qa_transfer.py", PROJECT / "scripts/run_mldr_heldout.py"]
        },
        "leakage_check": "skipped: development query hashes are not used. InSeNT training data is documented "
                         "separately in the results README.",
        "encoder": encoder_provenance(encoder),
        "runtime": runtime_provenance(encoder),
        "device": device,
        "dtype": str(encoder.model.dtype),
        "max_attention_cells": ATTENTION_CELLS,
        "replicates": RESAMPLES,
        "seed": 0,
        "query_batch_size": summary["base_study_config"]["query_batch_size"],
    }
    run_path = output / "run.json"
    if run_path.exists() and read_json(run_path) != run_info:
        raise ValueError("Existing results have a different run identity; use a new --out-dir")
    if not run_path.exists():
        atomic_json(run_path, run_info)
    run_id = fingerprint(run_info)
    print(f"{dataset.dataset}: {len(dataset.documents)} documents, {dataset.coverage['eligible_chunks']} chunks, "
          f"{len(dataset.queries)} queries; running {', '.join(requested)} on {device}", flush=True)

    meter = MeasuredForwards(encoder, ATTENTION_CELLS)  # The Jina zero-mask fast path does not apply here.
    meter.install()
    try:
        results, query_stats = evaluate(encoder, dataset, requested, meter, output, run_id,
                                        run_info["query_batch_size"])
    finally:
        meter.close()
        if device == "mps":
            torch.mps.empty_cache()

    finished = {}
    for policy in POLICIES:
        key = selection[policy]["variant_id"]
        path = output / "variants" / key / "result.json"
        if path.exists():
            row = read_json(path)
            if row["run_identity"] != run_id or row["query_vectors_sha256"] != query_stats["vectors_sha256"]:
                raise ValueError(f"Result {key} belongs to a different run")
            finished[key] = row
    complete = all(selection[p]["variant_id"] in finished for p in POLICIES)
    result = {
        "status": "complete" if complete else "partial",
        "run_identity": run_id, "query_encoding": query_stats,
        "comparison": compare(selection, finished),
        "variants": {key: {k: v for k, v in row.items() if k != "per_query"} for key, row in finished.items()},
    }
    atomic_json(output / "comparison.json", result)
    for key, row in sorted(finished.items(), key=lambda item: -item[1]["ndcg@10"]):
        print(f"{key:45s} nDCG@10={row['ndcg@10']:.4f} Recall@10={row['recall@10']:.4f} "
              f"encode={row['encode_seconds']:.1f}s tokens={row['input_tokens']:,}")
    for name, contrast in result["comparison"]["source_paired_bootstrap"].items():
        ndcg = contrast["ndcg@10"]
        if ndcg:
            print(f"{name}: nDCG@10 {ndcg['estimate']:+.4f} {[round(x, 4) for x in ndcg['interval_95']]}")
    print(f"Saved {output / 'comparison.json'} ({result['status']})")


if __name__ == "__main__":
    main()
