"""Run the full published MLDR training sweep with resumable standalone-policy shards."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

import torch
from filelock import FileLock
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latechunk.development_checkpoint import MeasuredForwards, load_checkpoint, save_checkpoint
from latechunk.development_data import DevelopmentCorpus, atomic_json, prepare_development_data, read_json, sha256_file
from latechunk.development_selection import freeze_development, summarize_development, variant_grid
from latechunk.encoding import Encoder
from latechunk.study_data import fingerprint
from latechunk.study_experiment import (
    StudyConfig, _metric_rows, _rank, encode_policy, encoder_provenance, runtime_provenance, validate_phase,
)

MODEL = "jinaai/jina-embeddings-v2-small-en"
REVISION = "44e7d1d6caec8c883c2d4b207588504d519788d0"
MODEL_LIMIT = 8192
REPRESENTATIVE = (
    "naive", "naive_prefix", "late", "long_late-cap1024-overlap256",
    "local_contextual-cap1024", "sticky-cap1024", "content_anchored-cap1024-k4-prefix0",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True, help="Pinned full prepare_conteb.py training export")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--documents-per-shard", type=int, default=8)
    parser.add_argument("--max-attention-cells", type=int, default=8_388_608, help="Microbatch padded length squared times its size")
    parser.add_argument("--max-new-shards", type=int, help="Pause after this many newly encoded shards")
    parser.add_argument("--prepare-only", action="store_true", help="Write the full-corpus eligibility and token checkpoint only")
    args = parser.parse_args()
    limits = (args.threads, args.batch_size, args.query_batch_size, args.documents_per_shard, args.max_attention_cells)
    if min(limits) <= 0 or (args.max_new_shards is not None and args.max_new_shards < 1):
        parser.error("Execution limits must be positive")
    return args


def plan_shards(entries, documents_per_shard):
    offset, shards = 0, []
    for start in range(0, len(entries), documents_per_shard):
        end = min(start + documents_per_shard, len(entries))
        rows = sum(len(entry["chunk_ids"]) for entry in entries[start:end])
        shards.append({"doc_start": start, "doc_end": end, "row_start": offset, "row_end": offset + rows})
        offset += rows
    return shards


def run_identity(args, dataset_index, encoder, base):
    project = Path(__file__).resolve().parents[1]
    sources = [*sorted((project / "latechunk").glob("*.py")), Path(__file__).resolve()]
    return {
        "schema": "latechunk.mldr.development.v1", "dataset": dataset_index["source"],
        "fingerprints": dataset_index["fingerprints"], "coverage": dataset_index["coverage"],
        "encoder": encoder_provenance(encoder), "environment": runtime_provenance(encoder),
        "hardware": {"machine": platform.machine(), "processor": platform.processor()},
        "base_study_config": asdict(base), "threads": torch.get_num_threads(),
        "max_attention_cells": args.max_attention_cells, "documents_per_shard": args.documents_per_shard,
        "zero_padding_mask_fast_path": True,
        "sources": {str(path.relative_to(project)).replace("\\", "/"): sha256_file(path) for path in sources},
        "planned_variants": variant_grid(), "seed": 0,
    }


def load_completed(root, expected, identity):
    rows = {}
    for variant in expected:
        key = variant["variant_id"]
        path = root / "variants" / key / "result.json"
        if path.is_file():
            row = read_json(path)
            if row.get("run_identity") != identity or any(row.get(field) != value for field, value in variant.items()):
                raise ValueError(f"Invalid result provenance: {path}")
            if row.get("status") != "complete" or "per_query" not in row:
                raise ValueError(f"Incomplete result file: {path}")
            rows[key] = row
    return rows


def checkpoint_stats(path, key, part, width, encoder, meter, corpus, policy, config):
    rows = part["row_end"] - part["row_start"]
    if path.exists():
        _, stats = load_checkpoint(path, key, rows, width)
        return stats, False
    if shutil.disk_usage(path.parent.parent.parent).free < 1024 ** 3:
        raise RuntimeError("Less than 1 GiB of free space for checkpoints")
    shard = corpus.study(corpus.document(i) for i in range(part["doc_start"], part["doc_end"]))
    meter.reset()
    started = perf_counter()
    vectors = encode_policy(encoder, shard, policy, config)
    stats = meter.statistics | {"encode_seconds": perf_counter() - started}
    if vectors.shape != (rows, width):
        raise ValueError(f"Expected {(rows, width)}, got {tuple(vectors.shape)}")
    save_checkpoint(path, vectors, key, stats)
    return stats, True


def local_alias(variant, completed, dataset_index):
    needed = dataset_index["max_wrapped_radius_one_neighborhood"]
    if variant["policy"] != "local_contextual" or variant["config"]["context_cap"] < needed:
        return None
    return next((row for row in completed.values() if row["policy"] == "local_contextual"
                 and row["config"]["context_cap"] >= needed), None)


def preflight(root, encoder, meter, corpus, identity):
    path = root / "resource-preflight.json"
    if path.is_file():
        existing = read_json(path)
        if existing["run_identity"] != identity or existing["status"] != "complete":
            raise ValueError("Invalid full-length preflight checkpoint")
        meter.use_zero_mask_fast_path()
        return
    position = max(range(len(corpus.index["documents"])), key=lambda i: corpus.index["documents"][i]["wrapped_tokens"])
    document = corpus.document(position)
    small = encoder.tokenizer("Verify exact ALiBi attention without padding.", truncation=False)["input_ids"]
    expected = meter.original([small])[0]
    meter.use_zero_mask_fast_path()
    actual = meter([small])[0]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    meter.reset()
    print(f"Preflighting the longest Full Late singleton: {document.doc_id}, {len(document.chunked.input_ids)} tokens", flush=True)
    peak_before = memory_observation()
    vectors = encode_policy(encoder, corpus.study((document,)), "late", StudyConfig(batch_size=1))
    if vectors.shape[0] != len(document.chunks) or not torch.isfinite(vectors).all():
        raise ValueError("Longest Full Late singleton did not encode every target")
    atomic_json(path, {"run_identity": identity, "status": "complete", "doc_id": document.doc_id,
                       "tokens": len(document.chunked.input_ids), "chunks": len(document.chunks),
                       "zero_mask_max_error": (actual - expected).abs().max().item(), "forward": meter.statistics,
                       "memory_before": peak_before, "memory_after": memory_observation()})


def memory_observation():
    try:
        import psutil

        memory = psutil.Process().memory_info()
        return {"available_bytes": psutil.virtual_memory().available, "process_rss_bytes": memory.rss,
                "process_peak_rss_bytes": getattr(memory, "peak_wset", None)}
    except ImportError:
        return {}


def query_checkpoint(path, identity, encoder, meter, corpus, config, width):
    if path.exists():
        return load_checkpoint(path, {"run": identity, "queries": True}, len(corpus.queries), width)
    meter.reset()
    started = perf_counter()
    vectors = encoder.encode_texts([query.text for query in corpus.queries], batch_size=config.query_batch_size)
    stats = meter.statistics | {"encode_seconds": perf_counter() - started}
    save_checkpoint(path, vectors, {"run": identity, "queries": True}, stats)
    return vectors, stats


def finalize_variant(root, identity, variant, parts, width, query_vectors, corpus, config):
    key = variant["variant_id"]
    n = corpus.index["coverage"]["eligible_chunks"]
    vectors = torch.empty((n, width), dtype=torch.float32)
    aggregate = {}
    for position, part in enumerate(parts):
        start, end = part["row_start"], part["row_end"]
        encoded, statistics = load_checkpoint(root / "variants" / key / f"shard-{position:05d}.pt",
                                              {"run": identity, "variant": key, "part": part}, end - start, width)
        vectors[start:end].copy_(encoded)
        for field, value in statistics.items():
            aggregate[field] = max(aggregate.get(field, 0), value) if field == "max_padded_length" else aggregate.get(field, 0) + value
    dataset = ranking_study(corpus)
    started = perf_counter()
    rows = _metric_rows(_rank(query_vectors, vectors, dataset, config.k), dataset, config.k)
    return aggregate | {"retrieve_evaluate_seconds": perf_counter() - started, "chunks": n, "per_query": rows,
                        "ndcg@10": mean(row["ndcg@10"] for row in rows.values()),
                        "recall@10": mean(row["recall@10"] for row in rows.values())}


def ranking_study(corpus):
    return corpus.study(SimpleNamespace(chunks=tuple(SimpleNamespace(chunk_id=key) for key in row["chunk_ids"]))
                        for row in corpus.index["documents"])


def write_report(root, index, summary):
    coverage = index["coverage"]
    rows = summary["variants"]
    sections = [
        "# MLDR development experiments", "",
        f"**{len(rows)} of {summary['expected_variants']} policy settings complete.** "
        "[Live progress](progress.json) records the current checkpoint. The table uses completed, full-corpus scores.", "",
        "## Dataset", "",
        f"Pinned ConTEB MLDR training revision `{index['source']['revision']}`. The common policy kept "
        f"{coverage['eligible_documents']:,} of {coverage['source_documents']:,} documents, "
        f"{coverage['eligible_chunks']:,} of {coverage['candidate_chunks']:,} native chunks, and "
        f"{coverage['eligible_queries']:,} of {coverage['source_queries']:,} queries. "
        f"Eligible queries have {coverage['eligible_positive_qrels']:,} positive qrels out of "
        f"{coverage['source_positive_qrels']:,} published positives. [Coverage and fingerprints](data-index.json)", "",
        "| Eligible distribution | Min | Median | p95 | Max |", "|---|---:|---:|---:|---:|",
    ]
    for key, label in (("document_length", "Wrapped tokens per document"), ("chunk_length", "Tokens per native chunk"),
                       ("chunks_per_document", "Chunks per document"), ("query_length", "Wrapped query tokens")):
        numbers = index[key]
        sections.append(f"| {label} | {numbers['min']:,} | {numbers['p50']:,} | {numbers['p95']:,} | {numbers['max']:,} |")
    sections.extend(["", "## Completed policy settings", "",
                     "| Setting | nDCG@10 | Recall@10 | Encode (s) | Input tokens | Calls | Groups/windows | Chunks |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for row in rows:
        key = row["variant_id"]
        sections.append(f"| [{key}](variants/{key}/result.json) | {row['ndcg@10']:.5f} | {row['recall@10']:.5f} | "
                        f"{row['encode_seconds']:.1f} | {row['input_tokens']:,} | {row['encoder_calls']:,} | "
                        f"{row['encoding_groups']:,} | {row['chunks']:,} |")
    if not rows:
        sections += ["", "Full-corpus ranking starts after every shard of a policy setting has been verified."]
    sections += ["", "## Configuration selection", "",
                 "Within each policy and profile, choose the lowest-token candidate within 0.01 nDCG@10 of its best "
                 "development result. Break ties by higher nDCG@10, higher Recall@10, and stable ID. "
                 "Standalone latency and input tokens receive separate Pareto frontiers. Paired source-document "
                 "intervals describe development comparisons.", ""]
    for label, profile in summary["profiles"].items():
        if profile["selected"]:
            sections.append(f"- **{label}** token frontier: " + ", ".join(profile["pareto"]["input_tokens"]))
    if summary["status"] == "complete":
        sections += ["", "[Overall frozen selection](frozen-overall.json) · [Cap 1,024](frozen-cap1024.json) · "
                     "[Cap 2,048](frozen-cap2048.json) · [Cap 4,096](frozen-cap4096.json)"]
    else:
        sections += ["", "The freeze gate requires a completed result for every planned setting."]
    sections += ["", "[Comparison, unfinished variants, and paired intervals](comparison.json) · [Exact commands](RUN.md)", ""]
    path = root / "REPORT.md"
    temporary = path.with_suffix(".md.part")
    temporary.write_text("\n".join(sections), encoding="utf-8")
    temporary.replace(path)


def publish_summary(root, expected, completed, corpus, encoder, base, settings):
    summary = summarize_development(list(completed.values()), expected=expected)
    atomic_json(root / "comparison.json", summary)
    if summary["status"] == "complete":
        for cap in (None, 1024, 2048, 4096):
            frozen = freeze_development(summary, dataset=ranking_study(corpus), encoder_settings=settings,
                                        encoder=encoder, base_config=base, context_cap=cap)
            name = "overall" if cap is None else f"cap{cap}"
            path = root / f"frozen-{name}.json"
            if path.is_file() and read_json(path) != frozen:
                raise ValueError(f"Existing frozen profile differs: {path}")
            if not path.is_file():
                atomic_json(path, frozen)
    write_report(root, corpus.index, summary)


def execute(args, dataset_index):
    root = args.out_dir
    settings = {"model": MODEL, "model_revision": REVISION, "tokenizer_revision": REVISION, "max_length": MODEL_LIMIT}
    encoder = Encoder(MODEL, device=args.device, max_length=MODEL_LIMIT, model_revision=REVISION, tokenizer_revision=REVISION)
    base = StudyConfig(batch_size=args.batch_size, query_batch_size=args.query_batch_size, overlap=256)
    metadata = run_identity(args, dataset_index, encoder, base)
    manifest_path = root / "run.json"
    if manifest_path.exists() and read_json(manifest_path) != metadata:
        raise ValueError("Existing run identity differs. Resume using its exact code and settings.")
    if not manifest_path.exists():
        atomic_json(manifest_path, metadata)
    identity = fingerprint(metadata)
    corpus = DevelopmentCorpus(args.native, root, dataset_index)
    gc.collect()
    validate_phase("development", corpus.study(), encoder=encoder)
    meter = MeasuredForwards(encoder, args.max_attention_cells)
    meter.install()
    try:
        expected = metadata["planned_variants"]
        completed = load_completed(root, expected, identity)
        publish_summary(root, expected, completed, corpus, encoder, base, settings)
        preflight(root, encoder, meter, corpus, identity)
        width = encoder.model.config.hidden_size
        queries, query_stats = query_checkpoint(root / "query-embeddings.pt", identity, encoder, meter, corpus, base, width)
        atomic_json(root / "query-timing.json", query_stats)
        ordered = sorted(expected, key=lambda item: REPRESENTATIVE.index(item["variant_id"])
                         if item["variant_id"] in REPRESENTATIVE else len(REPRESENTATIVE))
        parts = plan_shards(dataset_index["documents"], args.documents_per_shard)
        new_shards = 0
        for variant in ordered:
            key, policy = variant["variant_id"], variant["policy"]
            if key in completed:
                continue
            config = replace(base, **variant["config"])
            config.validate(encoder.max_length)
            location = root / "variants" / key
            location.mkdir(parents=True, exist_ok=True)
            alias = local_alias(variant, completed, dataset_index)
            if alias is None:
                elapsed = 0.0
                for position, part in enumerate(parts):
                    stats, new = checkpoint_stats(location / f"shard-{position:05d}.pt",
                                                  {"run": identity, "variant": key, "part": part}, part, width,
                                                  encoder, meter, corpus, policy, config)
                    elapsed += stats["encode_seconds"]
                    if not new:
                        continue
                    new_shards += 1
                    state = {"status": "encoding", "variant_id": key, "shards_complete": position + 1,
                             "shards_total": len(parts), "documents_complete": part["doc_end"],
                             "chunks_complete": part["row_end"], "standalone_encode_seconds_complete": elapsed,
                             "variants_complete": len(completed), "variants_total": len(expected),
                             "last_shard": stats, "memory": memory_observation()}
                    atomic_json(root / "progress.json", state)
                    print(f"{key}: shard {position + 1}/{len(parts)}; {part['row_end']:,} chunks; {elapsed:.1f}s standalone", flush=True)
                    if args.max_new_shards is not None and new_shards >= args.max_new_shards:
                        atomic_json(root / "progress.json", state | {"status": "paused_at_checkpoint"})
                        publish_summary(root, expected, completed, corpus, encoder, base, settings)
                        return
                metrics = finalize_variant(root, identity, variant, parts, width, queries, corpus, config)
            else:
                metrics = alias | {"reused_from": alias["variant_id"],
                                   "reuse_basis": "Both caps admit every complete radius-one neighborhood; identical inputs and spans",
                                   "standalone_timing_source": alias["variant_id"]}
            result = metrics | variant | {
                "status": "complete", "run_identity": identity, "encoder": metadata["encoder"],
                "coverage": metadata["coverage"], "fingerprints": metadata["fingerprints"],
                "base_study_config": asdict(base), "effective_config": asdict(config),
                "timing_scope": "standalone document-shard planning, encoding and pooling; checkpoint I/O separate",
            }
            atomic_json(location / "result.json", result)
            completed[key] = result
            publish_summary(root, expected, completed, corpus, encoder, base, settings)
            print(f"Completed {key}: nDCG@10={result['ndcg@10']:.6f}, Recall@10={result['recall@10']:.6f}", flush=True)
        publish_summary(root, expected, completed, corpus, encoder, base, settings)
        atomic_json(root / "progress.json", {"status": "complete", "variants_complete": len(completed),
                                              "variants_total": len(expected)})
    finally:
        meter.close()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(args.out_dir / ".executor.lock", timeout=0):
        torch.manual_seed(0)
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
        dataset_index = prepare_development_data(args.native, args.out_dir, tokenizer, max_length=MODEL_LIMIT)
        if args.prepare_only:
            print(json.dumps(dataset_index["coverage"], indent=2))
            return
        del tokenizer
        gc.collect()
        try:
            execute(args, dataset_index)
        except (Exception, KeyboardInterrupt) as exc:
            progress_path = args.out_dir / "progress.json"
            state = read_json(progress_path) if progress_path.exists() else {}
            atomic_json(args.out_dir / "last-failure.json", {"type": type(exc).__name__, "message": str(exc),
                                                           "last_checkpoint": state})
            raise


if __name__ == "__main__":
    main()
