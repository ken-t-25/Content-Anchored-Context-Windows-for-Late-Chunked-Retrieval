"""Transfer evaluation on COVID-QA dataset: apply the MLDR development selections to another
ConTEB dataset (COVID-QA; Insurance also works) without any re-tuning.

The selected settings are read directly from the committed MLDR development summary
(benchmarks/mldr/development/comparison.json). The run encodes the transfer corpus once per unique
selected setting (shared across the overall, cap1024, cap2048 and cap4096 profiles), ranks, and
writes per-setting results plus, per profile, a source-paired bootstrap of Content-Anchored minus
Long Late. Results are checkpointed per setting, so an interrupted run resumes where it stopped.

Example:
  python scripts/run_covid_qa_transfer.py --native results/conteb-transfer/covid-qa.json \
      --out-dir results/conteb-transfer/covid-qa --device mps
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
    NONINFERIORITY_MARGIN, POLICIES, StudyConfig, encoder_provenance, resolve_policy_configs,
    runtime_provenance, source_paired_bootstrap,
)
from scripts.run_mldr_heldout import ATTENTION_CELLS, METRICS, RESAMPLES, evaluate  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
DEVELOPMENT_SUMMARY = PROJECT / "benchmarks/mldr/development/comparison.json"
DEVELOPMENT_DATASET = "conteb-mldr"
# Summary profile key -> profile name used in outputs (same names as the held-out runner).
PROFILES = {"overall": "overall", "4096": "cap4096", "1024": "cap1024", "2048": "cap2048"}


def plan_from_summary(summary: dict) -> tuple[dict, dict]:
    """Return ({profile: {policy: selection}}, {variant_id: (policy, StudyConfig)}) from the summary."""
    if summary.get("status") != "complete" or summary.get("unfinished"):
        raise ValueError("The development summary is incomplete; selections are not final")
    max_length = summary["provenance"]["encoder"]["max_length"]
    base = StudyConfig(**summary["base_study_config"])
    if base.k != 10:
        raise ValueError("Expected Top-10 development settings")
    profiles, variants = {}, {}
    for key, name in PROFILES.items():
        selected = summary["profiles"][key]["selected"]
        if set(selected) != set(POLICIES):
            raise ValueError(f"Profile {key} lacks a selection for every policy")
        resolved = resolve_policy_configs(base, {policy: selected[policy]["policy_config"] for policy in POLICIES})
        for policy, config in resolved.items():
            config.validate(max_length, method=policy)
            variant_id = selected[policy]["variant_id"]
            if variant_id in variants and variants[variant_id] != (policy, config):
                raise ValueError(f"Conflicting settings for {variant_id}")
            variants[variant_id] = policy, config
        profiles[name] = {policy: {"variant_id": selected[policy]["variant_id"],
                                   "policy_config": selected[policy]["policy_config"]} for policy in POLICIES}
    return profiles, variants


def check_transfer_data(dataset) -> None:
    """The held-out phase checks, minus the development query overlap check."""
    if dataset.level != "chunk":
        raise ValueError("Transfer evaluation requires native chunk-level relevance labels")
    if dataset.split.lower() not in {"test", "held-out", "held_out"}:
        raise ValueError("Export the transfer dataset with --split test")
    if dataset.dataset == DEVELOPMENT_DATASET:
        raise ValueError("Transfer evaluation requires a dataset other than the development dataset")
    if not dataset.queries or not dataset.documents:
        raise ValueError("Empty transfer evaluation after applying shared eligibility")


def compare_profile(selection: dict, results: dict) -> dict:
    """Content-Anchored minus Long Late for one profile's selected settings (descriptive on transfer data)."""
    keys = {policy: choice["variant_id"] for policy, choice in selection.items()}
    anchored = results[keys["content_anchored"]]["per_query"]
    positional = results[keys["long_late"]]["per_query"]
    paired = {metric: source_paired_bootstrap(anchored, positional, metric, replicates=RESAMPLES, seed=0)
              for metric in METRICS}
    estimate = paired["ndcg@10"]
    return {
        "methods": keys,
        "content_anchored_vs_long_late_source_paired_bootstrap": paired,
        "noninferiority": {
            "contrast": "content_anchored_minus_long_late_ndcg@10",
            "lower_bound_threshold": NONINFERIORITY_MARGIN,
            "meets_threshold": None if estimate is None else estimate["interval_95"][0] > NONINFERIORITY_MARGIN,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--native", type=Path, required=True, help="prepare_conteb.py export with --split test")
    parser.add_argument("--summary", type=Path, default=DEVELOPMENT_SUMMARY, help="MLDR development comparison.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    parser.add_argument("--limit-docs", type=int, help="Smoke/timing run on the first N documents only")
    args = parser.parse_args()
    output = args.out_dir
    if (output / "comparison.json").exists():
        parser.error(f"Completed run already exists in {output}. Use a new output directory.")

    summary = read_json(args.summary)
    profiles, variants = plan_from_summary(summary)
    pinned = summary["provenance"]["encoder"]
    device = args.device or pick_device()
    torch.manual_seed(0)
    encoder = Encoder(pinned["model"], device=device, max_length=pinned["max_length"],
                      model_revision=pinned["model_revision"], tokenizer_revision=pinned["tokenizer_revision"])
    if encoder_provenance(encoder) != pinned:
        raise ValueError("Encoder or tokenizer differs from the one used for development selection")
    dataset = prepare_native(encoder, load_native(args.native), limit_docs=args.limit_docs)
    check_transfer_data(dataset)

    run_info = {
        "phase": "transfer",
        "scope": "smoke" if args.limit_docs is not None else "transfer",
        "primary": "overall",
        "source": read_json(args.native)["source"],
        "dataset": dataset.dataset,
        "evaluation_level": dataset.level,
        "coverage": dataset.coverage,
        "fingerprints": dataset.fingerprints,
        "development_selection": {
            "summary": str(args.summary.resolve().relative_to(PROJECT)) if args.summary.resolve().is_relative_to(PROJECT) else str(args.summary),
            "dataset": DEVELOPMENT_DATASET,
            "selection_rule": summary["selection_rule"],
            "profiles": profiles
        },
        # Code identity as in the MLDR runners: per-file hashes of the code that ran (covers uncommitted
        # edits); the git commit is recorded by runtime_provenance as project_revision.
        "sources": {
            path.name: sha256_file(path)
            for path in [*sorted((PROJECT / "latechunk").glob("*.py")), Path(__file__).resolve()]
        },
        "leakage_check": "skipped: cross-dataset transfer; development query hashes are not used",
        "encoder": encoder_provenance(encoder),
        "runtime": runtime_provenance(encoder),
        "device": device,
        "max_attention_cells": ATTENTION_CELLS,
        "replicates": RESAMPLES,
        "seed": 0,
        "query_batch_size": summary["base_study_config"]["query_batch_size"],
        "noninferiority_note": "The pre-declared decision rule applies to MLDR held-out. On transfer data the "
                               "Content-Anchored minus Long Late interval is descriptive.",
        "timing": "Standalone planning, document encoding and pooling per unique selected setting. Shared queries timed separately.",
    }
    run_path = output / "run.json"
    if run_path.exists() and read_json(run_path) != run_info:
        raise ValueError("Existing results have a different run identity; use a new --out-dir")
    if not run_path.exists():
        atomic_json(run_path, run_info)
    print(f"{dataset.dataset}: {len(dataset.documents)} documents, {dataset.coverage['eligible_chunks']} chunks, "
          f"{len(dataset.queries)} queries; {len(variants)} unique selected settings on {device}", flush=True)

    meter = MeasuredForwards(encoder, ATTENTION_CELLS)
    meter.install()
    try:
        probe = encoder.tokenizer("Check the unpadded attention path.")["input_ids"]
        reference = meter.original([probe])[0]
        meter.use_zero_mask_fast_path()
        torch.testing.assert_close(meter([probe])[0], reference, atol=1e-5, rtol=1e-4)
        results, query_stats = evaluate(encoder, dataset, variants, meter, output, fingerprint(run_info),
                                        run_info["query_batch_size"])
    finally:
        meter.close()
    result = {
        "status": "complete", "run_identity": fingerprint(run_info), "query_encoding": query_stats,
        "profiles": {name: compare_profile(selection, results) for name, selection in profiles.items()},
        "variants": {key: {k: v for k, v in row.items() if k != "per_query"} for key, row in results.items()},
    }
    atomic_json(output / "comparison.json", result)
    for key, row in sorted(results.items(), key=lambda item: -item[1]["ndcg@10"]):
        print(f"{key:45s} nDCG@10={row['ndcg@10']:.4f} Recall@10={row['recall@10']:.4f} "
              f"encode={row['encode_seconds']:.1f}s tokens={row['input_tokens']:,}")
    print(f"Saved {output / 'comparison.json'}")


if __name__ == "__main__":
    main()
