"""Evaluate frozen MLDR profiles on one shared, full test corpus with CUDA."""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latechunk.development_checkpoint import MeasuredForwards, tensor_digest
from latechunk.development_data import atomic_json, read_json, sha256_file
from latechunk.encoding import Encoder
from latechunk.study_data import fingerprint, load_native, prepare_native
from latechunk.study_experiment import (
    NONINFERIORITY_MARGIN, POLICIES, StudyConfig, _metric_rows, _rank, encode_policy,
    encoder_provenance, read_frozen_config, resolve_policy_configs, runtime_provenance,
    source_paired_bootstrap, validate_phase,
)

TEST_SOURCE = {
    "repo": "illuin-conteb/mldr-conteb-eval",
    "revision": "c92e395930e9d765306aaec76da607c0f1e0835a",
    "split": "test",
}
PROFILES = ("overall", "cap4096", "cap1024", "cap2048")
METRICS = ("ndcg@10", "recall@10")
RESAMPLES = 10_000
ATTENTION_CELLS = 8_388_608


def frozen_plan(directory):
    profiles = {}
    variants = {}
    for name in PROFILES:
        frozen = read_frozen_config(directory / f"frozen-{name}.json")
        selection = frozen["development_selection"]
        if selection["profile"] != name.removeprefix("cap") or frozen["development_split"] != "train":
            raise ValueError(f"Unexpected development profile for {name}")
        if profiles:
            primary = profiles["overall"]
            for key in ("dataset", "development_fingerprints", "development_query_text_hashes",
                        "encoder_settings", "encoder_provenance", "study_config"):
                if frozen[key] != primary[key]:
                    raise ValueError(f"Different {key} in {name}")
            if selection["comparison_summary_sha256"] != primary["development_selection"]["comparison_summary_sha256"]:
                raise ValueError(f"Different development comparison in {name}")
        base = StudyConfig(**frozen["study_config"])
        if base.k != 10 or frozen["dataset"] != "conteb-mldr":
            raise ValueError("Expected frozen MLDR Top-10 settings")
        resolved = resolve_policy_configs(base, frozen["policy_configs"])
        for method, config in resolved.items():
            config.validate(frozen["encoder_settings"]["max_length"], method=method)
            choice = selection["selected"][method]
            key = choice["variant_id"]
            if choice["policy_config"] != frozen["policy_configs"][method]:
                raise ValueError(f"Selected settings differ for {key}")
            if key in variants and variants[key] != (method, config):
                raise ValueError(f"Conflicting settings for {key}")
            variants[key] = method, config
        profiles[name] = frozen
    return profiles, variants


def compare(frozen, results):
    selected = frozen["development_selection"]["selected"]
    keys = {method: selected[method]["variant_id"] for method in POLICIES}
    anchored = results[keys["content_anchored"]]["per_query"]
    positional = results[keys["long_late"]]["per_query"]
    paired = {
        metric: source_paired_bootstrap(anchored, positional, metric, replicates=RESAMPLES, seed=0)
        for metric in METRICS
    }
    estimate = paired["ndcg@10"]
    return {
        "frozen_config_sha256": fingerprint(frozen),
        "methods": keys,
        "content_anchored_vs_long_late_source_paired_bootstrap": paired,
        "noninferiority": {
            "contrast": "content_anchored_minus_long_late_ndcg@10",
            "lower_bound_threshold": NONINFERIORITY_MARGIN,
            "meets_threshold": None if estimate is None else estimate["interval_95"][0] > NONINFERIORITY_MARGIN,
        },
    }


def check_vectors(vectors, count, width):
    if vectors.shape != (count, width) or not torch.isfinite(vectors).all():
        raise ValueError("Incomplete or nonfinite embedding matrix")
    norms = vectors.norm(dim=1)
    torch.testing.assert_close(norms, torch.ones_like(norms), rtol=1e-5, atol=1e-6)


def evaluate(encoder, dataset, variants, meter, output, run_id, query_batch_size):
    width = encoder.model.config.hidden_size
    meter.reset()
    started = perf_counter()
    queries = encoder.encode_queries([q.text for q in dataset.queries], batch_size=query_batch_size)
    query_stats = meter.statistics | {"encode_seconds": perf_counter() - started}
    check_vectors(queries, len(dataset.queries), width)
    query_stats["vectors_sha256"] = tensor_digest(queries)
    results = {}
    for key, (method, config) in variants.items():
        path = output / "variants" / key / "result.json"
        identity = {"run_identity": run_id, "variant_id": key, "policy": method,
                    "effective_config": asdict(config), "query_vectors_sha256": query_stats["vectors_sha256"]}
        if path.exists():
            row = read_json(path)
            if any(row[field] != value for field, value in identity.items()) or row["status"] != "complete":
                raise ValueError(f"Cannot resume incompatible result {key}")
            results[key] = row
            continue
        meter.reset()
        started = perf_counter()
        vectors = encode_policy(encoder, dataset, method, config)
        seconds = perf_counter() - started
        check_vectors(vectors, dataset.coverage["eligible_chunks"], width)
        started = perf_counter()
        rankings = _rank(queries, vectors, dataset, config.k)
        rows = _metric_rows(rankings, dataset, config.k)
        retrieval = perf_counter() - started
        row = identity | meter.statistics | {
            "status": "complete", "chunks": len(vectors), "encode_seconds": seconds,
            "retrieve_evaluate_seconds": retrieval, "per_query": rows,
            "chunk_fingerprint": dataset.fingerprints["chunks"], "vectors_sha256": tensor_digest(vectors),
            **{metric: mean(r[metric] for r in rows.values()) for metric in METRICS},
        }
        atomic_json(path, row)
        results[key] = row
        print(f"Saved {len(results)}/{len(variants)} {key} ({seconds:.2f}s)", flush=True)
    return results, query_stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--frozen-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.out_dir
    if (output / "comparison.json").exists():
        parser.error("Completed run already exists. Use a new output directory.")
    profiles, variants = frozen_plan(args.frozen_dir)
    primary = profiles["overall"]
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this study")
    torch.manual_seed(0)
    torch.set_num_threads(4)
    if read_json(args.native)["source"] != TEST_SOURCE:
        raise ValueError("Expected the pinned MLDR evaluation test manifest")
    native = load_native(args.native)
    if len(native.queries) != 100 or sum(len(doc.chunks) for doc in native.documents) != 1536:
        raise ValueError("Incomplete published test split")
    settings = primary["encoder_settings"]
    encoder = Encoder(settings["model"], device="cuda", max_length=settings["max_length"],
                      model_revision=settings["model_revision"], tokenizer_revision=settings["tokenizer_revision"])
    dataset = prepare_native(encoder, native)
    for frozen in profiles.values():
        validate_phase("held-out", dataset, frozen, encoder)
    if not dataset.queries or not dataset.documents:
        raise ValueError("Empty held-out evaluation after applying shared eligibility")
    sources = sorted(Path(__file__).resolve().parents[1].joinpath("latechunk").glob("*.py"))
    run = {
        "phase": "held-out", "primary": "overall", "source": TEST_SOURCE,
        "evaluation_level": dataset.level, "coverage": dataset.coverage, "fingerprints": dataset.fingerprints,
        "frozen_files": {name: sha256_file(args.frozen_dir / f"frozen-{name}.json") for name in profiles},
        "encoder": encoder_provenance(encoder), "runtime": runtime_provenance(encoder),
        "gpu": torch.cuda.get_device_name(), "dtype": str(encoder.model.dtype),
        "sources": {path.name: sha256_file(path) for path in [*sources, Path(__file__)]},
        "max_attention_cells": ATTENTION_CELLS, "replicates": RESAMPLES, "seed": 0,
        "query_batch_size": primary["study_config"]["query_batch_size"],
        "timing": "Standalone planning, document encoding and pooling per unique frozen setting. Shared queries timed separately.",
    }
    run_path = output / "run.json"
    if run_path.exists() and read_json(run_path) != run:
        raise ValueError("Existing results have a different run identity")
    if not run_path.exists():
        atomic_json(run_path, run)
    print("Eligible documents, chunks, queries:", len(dataset.documents), dataset.coverage["eligible_chunks"],
          len(dataset.queries), "on", run["gpu"], flush=True)
    meter = MeasuredForwards(encoder, ATTENTION_CELLS)
    meter.install()
    try:
        probe = encoder.tokenizer("Check the unpadded attention path.")["input_ids"]
        reference = meter.original([probe])[0]
        meter.use_zero_mask_fast_path()
        torch.testing.assert_close(meter([probe])[0], reference, atol=1e-6, rtol=1e-5)
        results, query_stats = evaluate(encoder, dataset, variants, meter, output, fingerprint(run),
                                        run["query_batch_size"])
    finally:
        meter.close()
    summary = {
        "status": "complete", "run_identity": fingerprint(run), "query_encoding": query_stats,
        "profiles": {name: compare(frozen, results) for name, frozen in profiles.items()},
        "variants": {key: {k: v for k, v in row.items() if k != "per_query"} for key, row in results.items()},
    }
    atomic_json(output / "comparison.json", summary)
    print("All frozen MLDR held-out profiles complete.", flush=True)


if __name__ == "__main__":
    main()
