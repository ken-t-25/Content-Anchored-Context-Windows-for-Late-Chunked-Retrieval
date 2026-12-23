"""ConTEB Football: development sweep and held-out evaluation, with Jina or ModernColBERT + InSeNT.

Football is split by scripts/split_football.py into development and held-out (test) documents. This runner
  --phase development  evaluates the 27-setting grid (caps 512, 1024 and 2048; no Football document exceeds
                       4,096 tokens) on the development documents and selects each policy's setting with the
                       MLDR rule: highest development nDCG@10, then lowest input tokens within 0.01.
  --phase held-out     evaluates each profile's selected settings (overall, cap512, cap1024, cap2048) once on
                       the held-out documents and reports source-paired contrasts.
Each encoder is tuned on its own development run. The common settings (batch sizes, k, local radius) are the
MLDR ones. The held-out run refuses to start unless its documents and query texts are disjoint from the
development run's and both manifests come from the same split record.

Pre-declared before the held-out run: the MLDR decision rule carries over. Content-Anchored is non-inferior to
Long Late in the primary (overall) profile if the lower 95% bound of their nDCG@10 difference exceeds -0.02.

Jina scoring is cosine over mean-pooled chunk vectors, as in every Jina study. ColBERT scoring is late
interaction, as in run_colbert_insent.py; its primary query variant (zeroed [MASK] expansion) drives
selection, and the expanded variant is reported alongside.

Example:
  python scripts/run_football.py --encoder jina --phase development \\
      --native results/football/development.json --out-dir results/football/jina/development
  python scripts/run_football.py --encoder jina --phase held-out --native results/football/test.json \\
      --selection results/football/jina/development/comparison.json --out-dir results/football/jina/heldout
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latechunk.development_checkpoint import MeasuredForwards, tensor_digest  # noqa: E402
from latechunk.development_data import atomic_json, read_json, sha256_file  # noqa: E402
from latechunk.development_selection import summarize_development, variant_grid  # noqa: E402
from latechunk.encoding import Encoder, pick_device  # noqa: E402
from latechunk.study_data import fingerprint, load_native, prepare_native  # noqa: E402
from latechunk.study_experiment import (  # noqa: E402
    NONINFERIORITY_MARGIN, POLICIES, StudyConfig, _metric_rows, encode_policy, encoder_provenance,
    resolve_policy_configs, runtime_provenance, source_paired_bootstrap,
)
from scripts.run_colbert_insent import (  # noqa: E402
    DOCUMENT_MARKER, MODELS, VARIANTS, capture_projected, dense_weight, query_tokens,
)
from scripts.run_insent_check import CONTRASTS  # noqa: E402
from scripts.run_insent_maxsim import maxsim_scores, rank  # noqa: E402
from scripts.run_mldr_heldout import ATTENTION_CELLS, METRICS, RESAMPLES, evaluate  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
MLDR_SUMMARY = PROJECT / "benchmarks/mldr/development/comparison.json"
DATASET = "conteb-football"
CAPS = (512, 1024, 2048)
PROFILES = {"overall": "overall", **{str(cap): f"cap{cap}" for cap in CAPS}}
COLBERT = "modern-colbert-insent"
SPLITS = {"development": "development", "held-out": "test"}


def load_encoder(kind: str, device: str):
    """Return (encoder, ColBERT projection or None)."""
    pinned = read_json(MLDR_SUMMARY)["provenance"]["encoder"]
    if kind == "jina":
        encoder = Encoder(pinned["model"], device=device, max_length=pinned["max_length"],
                          model_revision=pinned["model_revision"], tokenizer_revision=pinned["tokenizer_revision"])
        if encoder_provenance(encoder) != pinned:
            raise ValueError("The Jina encoder differs from the pinned study encoder")
        return encoder, None
    spec = MODELS[COLBERT]
    encoder = Encoder(spec["name"], device=device, max_length=pinned["max_length"], model_revision=spec["revision"],
                      trust_remote_code=False, document_prompt=DOCUMENT_MARKER, chunk_separator=True)
    if encoder.model.dtype != torch.float32:
        raise ValueError("Expected float32 inference")
    if encoder._document_prefix_ids != (encoder.tokenizer.convert_tokens_to_ids(DOCUMENT_MARKER),):
        raise ValueError("The [D] marker must be a single added token")
    return encoder, dense_weight(spec)


def base_config() -> StudyConfig:
    return StudyConfig(**read_json(MLDR_SUMMARY)["base_study_config"])


def development_plan(base: StudyConfig) -> tuple[list[dict], dict]:
    grid = variant_grid(CAPS)
    variants = {}
    for row in grid:
        policy = row["policy"]
        overrides = {key: value for key, value in row["config"].items()}
        variants[row["variant_id"]] = policy, resolve_policy_configs(
            base, {p: overrides if p == policy else {} for p in POLICIES})[policy]
    return grid, variants


def selection_plan(selection: dict, base: StudyConfig) -> tuple[dict, dict]:
    """({profile: {policy: choice}}, {variant_id: (policy, config)}) from a Football development run."""
    summary = selection["summary"]
    if summary["status"] != "complete" or summary["unfinished"]:
        raise ValueError("The development selection is incomplete")
    if summary["base_study_config"] != asdict(base):
        raise ValueError("Development and held-out common settings differ")
    profiles, variants = {}, {}
    for key, name in PROFILES.items():
        selected = summary["profiles"][key]["selected"]
        if set(selected) != set(POLICIES):
            raise ValueError(f"Profile {key} lacks a selection for every policy")
        resolved = resolve_policy_configs(base, {p: selected[p]["policy_config"] for p in POLICIES})
        for policy, config in resolved.items():
            variant_id = selected[policy]["variant_id"]
            if variants.setdefault(variant_id, (policy, config)) != (policy, config):
                raise ValueError(f"Conflicting settings for {variant_id}")
        profiles[name] = {p: {"variant_id": selected[p]["variant_id"], "policy_config": selected[p]["policy_config"]}
                          for p in POLICIES}
    return profiles, variants


def evaluate_colbert(encoder, dataset, variants, meter, output, run_id, weight, query_batch_size, device):
    spec = MODELS[COLBERT]
    started = perf_counter()
    queries = query_tokens(encoder, [q.text for q in dataset.queries], spec["query_length"], weight, query_batch_size)
    query_stats = {"encode_seconds": perf_counter() - started,
                   "query_tokens_sha256": tensor_digest(torch.cat(queries["expanded"]))}
    ids = [chunk.chunk_id for doc in dataset.documents for chunk in doc.chunks]
    results = {}
    for key, (method, config) in variants.items():
        path = output / "variants" / key / "result.json"
        identity = {"run_identity": run_id, "variant_id": key, "policy": method, "effective_config": asdict(config),
                    "query_tokens_sha256": query_stats["query_tokens_sha256"]}
        if path.exists():
            row = read_json(path)
            if any(row[field] != value for field, value in identity.items()) or row["status"] != "complete":
                raise ValueError(f"Cannot resume incompatible result {key}")
            results[key] = row
            continue
        meter.reset()
        started = perf_counter()
        with capture_projected(weight) as capture:
            encoded = encode_policy(encoder, dataset, method, config)
        order = capture.order(encoded)
        encode_seconds = perf_counter() - started
        chunks = [capture.tokens[i] for i in order]
        del capture, encoded
        if len(chunks) != dataset.coverage["eligible_chunks"]:
            raise ValueError(f"{key} did not encode every chunk")
        started = perf_counter()
        per_variant = {suffix: _metric_rows(rank(maxsim_scores(queries[variant], chunks, device), ids, config.k),
                                            dataset, config.k)
                       for variant, suffix in VARIANTS.items()}
        row = identity | meter.statistics | {
            "status": "complete", "chunks": len(chunks), "chunk_tokens": sum(len(c) for c in chunks),
            "chunk_tokens_sha256": tensor_digest(torch.cat(chunks)), "encode_seconds": encode_seconds,
            "retrieve_evaluate_seconds": perf_counter() - started,
            "chunk_fingerprint": dataset.fingerprints["chunks"],
            **{f"{metric}{suffix}": mean(r[metric] for r in rows.values())
               for suffix, rows in per_variant.items() for metric in METRICS},
            **{f"per_query{suffix}": rows for suffix, rows in per_variant.items()},
        }
        atomic_json(path, row)
        results[key] = row
        print(f"Saved {len(results)}/{len(variants)} {key}: nDCG@10={row['ndcg@10']:.4f} "
              f"(expanded {row['ndcg@10_expanded']:.4f}) {encode_seconds:.1f}s", flush=True)
        del chunks
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
    return results, query_stats


def contrasts(selection: dict, results: dict, suffixes: tuple[str, ...]) -> dict:
    keys = {policy: choice["variant_id"] for policy, choice in selection.items()}
    out = {}
    for a, b in CONTRASTS:
        out[f"{a}_minus_{b}"] = {
            (suffix or "primary"): {metric: source_paired_bootstrap(results[keys[a]][f"per_query{suffix}"],
                                                                    results[keys[b]][f"per_query{suffix}"],
                                                                    metric, replicates=RESAMPLES, seed=0)
                                    for metric in METRICS}
            for suffix in suffixes
        }
    primary = out["content_anchored_minus_long_late"]["primary"]["ndcg@10"]
    return {"methods": keys, "source_paired_bootstrap": out,
            "noninferiority": {"contrast": "content_anchored_minus_long_late_ndcg@10",
                               "lower_bound_threshold": NONINFERIORITY_MARGIN,
                               "meets_threshold": primary["interval_95"][0] > NONINFERIORITY_MARGIN}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoder", choices=("jina", "colbert"), required=True)
    parser.add_argument("--phase", choices=tuple(SPLITS), required=True)
    parser.add_argument("--native", type=Path, required=True, help="development.json or test.json from split_football.py")
    parser.add_argument("--selection", type=Path, help="Development comparison.json (held-out phase only)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    parser.add_argument("--limit-docs", type=int, help="Smoke/timing run on the first N documents only")
    args = parser.parse_args()
    output = args.out_dir
    if (output / "comparison.json").exists():
        parser.error(f"Completed run already exists in {output}. Use a new output directory.")
    if (args.phase == "held-out") != (args.selection is not None):
        parser.error("--selection is required for, and only for, the held-out phase")

    native_payload = read_json(args.native)
    if native_payload["dataset"] != DATASET or native_payload["split"] != SPLITS[args.phase]:
        raise ValueError(f"Expected the Football {SPLITS[args.phase]} manifest from split_football.py")
    base = base_config()
    selection = None
    if args.phase == "development":
        grid, variants = development_plan(base)
        profiles = None
    else:
        selection = read_json(args.selection)
        if selection["encoder_kind"] != args.encoder or (
                selection["scope"] != "development" and args.limit_docs is None):
            raise ValueError("The selection must come from a full development run with the same encoder")
        if selection["source"]["study_split"] != native_payload["source"]["study_split"]:
            raise ValueError("Development and held-out manifests come from different split records")
        profiles, variants = selection_plan(selection, base)

    device = args.device or pick_device()
    torch.manual_seed(0)
    encoder, weight = load_encoder(args.encoder, device)
    for _, config in variants.values():
        config.validate(encoder.max_length)
    dataset = prepare_native(encoder, load_native(args.native), limit_docs=args.limit_docs)
    if dataset.level != "chunk" or not dataset.documents or not dataset.queries:
        raise ValueError("Expected a nonempty chunk-level evaluation")
    if args.limit_docs is None and dataset.coverage["excluded_documents"]:
        raise ValueError(f"Unexpected exclusions: {dataset.coverage['excluded_documents']}")
    query_hashes = sorted({fingerprint(q.text) for q in dataset.queries})
    doc_ids = sorted(doc.doc_id for doc in dataset.documents)
    if selection is not None:
        if set(query_hashes) & set(selection["query_text_hashes"]):
            raise ValueError("Held-out query texts overlap the development queries")
        if set(doc_ids) & set(selection["documents"]):
            raise ValueError("Held-out documents overlap the development documents")
        if selection["summary"]["provenance"]["encoder"] != encoder_provenance(encoder):
            raise ValueError("The held-out encoder differs from the development encoder")

    sources = [*sorted((PROJECT / "latechunk").glob("*.py")), Path(__file__).resolve(),
               PROJECT / "scripts/split_football.py", PROJECT / "scripts/run_mldr_heldout.py"]
    if args.encoder == "colbert":
        sources += [PROJECT / "scripts/run_colbert_insent.py", PROJECT / "scripts/run_insent_maxsim.py"]
    run_info = {
        "phase": f"football-{args.phase}",
        "encoder_kind": args.encoder,
        "scope": "smoke" if args.limit_docs is not None else args.phase,
        "source": native_payload["source"],
        "dataset": dataset.dataset,
        "split": dataset.split,
        "evaluation_level": dataset.level,
        "coverage": dataset.coverage,
        "fingerprints": dataset.fingerprints,
        "base_study_config": asdict(base),
        "caps": list(CAPS),
        "selection": None if selection is None else {
            "path": str(args.selection.resolve().relative_to(PROJECT)) if args.selection.resolve().is_relative_to(PROJECT) else str(args.selection),
            "sha256": sha256_file(args.selection), "rule": selection["summary"]["selection_rule"],
            "profiles": profiles},
        "noninferiority_rule": "Declared before the held-out run: Content-Anchored minus Long Late nDCG@10, primary "
                               "profile, lower 95% bound above -0.02.",
        "scoring": "cosine over mean-pooled chunk vectors" if args.encoder == "jina" else
                   "late interaction; primary = zeroed [MASK] expansion, expanded = kept",
        "sources": {str(path.relative_to(PROJECT)): sha256_file(path) for path in sources},
        "encoder": encoder_provenance(encoder),
        "runtime": runtime_provenance(encoder),
        "device": device,
        "max_attention_cells": ATTENTION_CELLS,
        "replicates": RESAMPLES,
        "seed": 0,
    }
    run_info = json.loads(json.dumps(run_info))
    run_id = fingerprint(run_info)
    run_path = output / "run.json"
    if run_path.exists() and read_json(run_path) != run_info:
        raise ValueError("Existing results have a different run identity; use a new --out-dir")
    if not run_path.exists():
        atomic_json(run_path, run_info)
    print(f"{args.encoder} {args.phase}: {len(dataset.documents)} documents, {dataset.coverage['eligible_chunks']} "
          f"chunks, {len(dataset.queries)} queries; {len(variants)} settings on {device}", flush=True)

    meter = MeasuredForwards(encoder, ATTENTION_CELLS)
    meter.install()
    try:
        if args.encoder == "jina":
            probe = encoder.tokenizer("Check the unpadded attention path.")["input_ids"]
            reference = meter.original([probe])[0]
            meter.use_zero_mask_fast_path()
            torch.testing.assert_close(meter([probe])[0], reference, atol=1e-5, rtol=1e-4)
            results, query_stats = evaluate(encoder, dataset, variants, meter, output, run_id, base.query_batch_size)
        else:
            results, query_stats = evaluate_colbert(encoder, dataset, variants, meter, output, run_id, weight,
                                                    base.query_batch_size, device)
    finally:
        meter.close()
    suffixes = ("",) if args.encoder == "jina" else tuple(VARIANTS.values())
    strip = {key: {k: v for k, v in row.items() if not k.startswith("per_query")} for key, row in results.items()}
    result = {"status": "complete", "run_identity": run_id, "encoder_kind": args.encoder,
              "scope": run_info["scope"], "source": native_payload["source"],
              "documents": doc_ids, "query_text_hashes": query_hashes, "query_encoding": query_stats}
    if args.phase == "development":
        rows = [{"variant_id": spec["variant_id"], "policy": spec["policy"], "config": spec["config"],
                 "status": "complete", "phase": "development", "encoder": run_info["encoder"],
                 "coverage": run_info["coverage"], "fingerprints": run_info["fingerprints"],
                 "base_study_config": run_info["base_study_config"], **results[spec["variant_id"]]}
                for spec in grid]
        result["summary"] = summarize_development(rows, expected=grid, caps=CAPS)
    else:
        result["profiles"] = {name: contrasts(choice, results, suffixes) for name, choice in profiles.items()}
    result["variants"] = strip
    atomic_json(output / "comparison.json", result)

    for key, row in sorted(strip.items(), key=lambda item: -item[1]["ndcg@10"]):
        print(f"{key:40s} nDCG@10={row['ndcg@10']:.4f} Recall@10={row['recall@10']:.4f} "
              f"tokens={row['input_tokens']:,} encode={row['encode_seconds']:.1f}s")
    if args.phase == "development":
        for key, profile in result["summary"]["profiles"].items():
            print(f"[{key}] " + ", ".join(f"{p}={c['variant_id']}" for p, c in profile["selected"].items()))
    else:
        for name, profile in result["profiles"].items():
            for contrast, by_variant in profile["source_paired_bootstrap"].items():
                ndcg = by_variant["primary"]["ndcg@10"]
                print(f"[{name}] {contrast}: {ndcg['estimate']:+.5f} {[round(x, 5) for x in ndcg['interval_95']]}")
    print(f"Saved {output / 'comparison.json'}")


if __name__ == "__main__":
    main()
