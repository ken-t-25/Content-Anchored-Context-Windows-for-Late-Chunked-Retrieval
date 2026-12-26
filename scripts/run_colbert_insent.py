"""Frozen ModernColBERT + InSeNT check (late interaction), and its untrained base for a reproduction check.

The ConTEB paper reports ModernColBERT + InSeNT at 90.1 (MLDR) and 67.7 (COVID-QA) nDCG@10, with the untrained
ModernColBERT + Late Chunking at 84.1 and 75.5. This script evaluates illuin-conteb/modern-colbert-insent
(or its base, lightonai/GTE-ModernColBERT-v1) under every study policy, with token-level MaxSim scoring.
It follows the authors' LateInteractionContextualEmbedder over a pylate 1.2.0 ColBERT:
  documents  [CLS] [D] chunk_1 [SEP] chunk_2 [SEP] ... chunk_n [SEP]; [D] is inserted after [CLS] in every
             encoder input. Hidden states are projected by the checkpoint's 768 -> 128 Dense layer, and
             each chunk keeps its own token vectors (no skiplist, no pooling).
  queries    [CLS] [Q] query [SEP], truncated to query_length and padded with [MASK] to query_length.
             The padding is not attended to. Two query variants are scored:
               primary   expansion rows are zero, as FlashAttention-2 (ModernBERT's default on CUDA) returns
                         for masked positions. They add nothing to MaxSim.
               expanded  the [MASK] rows' own outputs are kept, as SDPA/eager attention returns them.
  score      sum over query tokens of max(0, max cosine over the chunk's tokens), as in run_insent_maxsim.py.
Known difference: the authors' first chunk of each input also includes the [CLS] and [D] rows. Here every
chunk covers only its own tokens, as in the other InSeNT runs.

Settings are the overall-profile selections from the Jina MLDR development sweep, unchanged.

Example:
  python scripts/run_colbert_insent.py --model modern-colbert-insent --native results/insent/mldr-test.json \
      --out-dir results/colbert-insent/mldr-heldout
"""

from __future__ import annotations

import argparse
import gc
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import latechunk.encoding as encoding_module  # noqa: E402
import latechunk.group_encoding as group_encoding_module  # noqa: E402
from latechunk.development_checkpoint import MeasuredForwards, tensor_digest  # noqa: E402
from latechunk.development_data import atomic_json, read_json, sha256_file  # noqa: E402
from latechunk.encoding import Encoder, pick_device  # noqa: E402
from latechunk.study_data import fingerprint, load_native, prepare_native  # noqa: E402
from latechunk.study_experiment import (  # noqa: E402
    POLICIES, _metric_rows, encode_policy, encoder_provenance, runtime_provenance, source_paired_bootstrap,
)
from scripts.run_covid_qa_transfer import DEVELOPMENT_SUMMARY, PROJECT, plan_from_summary  # noqa: E402
from scripts.run_insent_check import CONTRASTS, MAIN_POLICIES, PROFILE, check_dataset  # noqa: E402
from scripts.run_insent_maxsim import SpanCapture, maxsim_scores, rank  # noqa: E402
from scripts.run_mldr_heldout import ATTENTION_CELLS, METRICS, RESAMPLES  # noqa: E402

MODELS = {
    "modern-colbert-insent": {"name": "illuin-conteb/modern-colbert-insent",
                              "revision": "0c5c10fcc407ead58153285bb03c944ae6c33a6d", "query_length": 32},
    "gte-moderncolbert": {"name": "lightonai/GTE-ModernColBERT-v1",
                          "revision": "25f6f7bb8237b7ae25ae1d9b805ce17c0d1cc639", "query_length": 48},
}
QUERY_MARKER = "[Q] "
DOCUMENT_MARKER = "[D] "
VARIANTS = {"primary": "", "expanded": "_expanded"}


class ProjectedCapture(SpanCapture):
    """SpanCapture that stores each span's tokens after the ColBERT Dense projection."""

    def __init__(self, original, weight: torch.Tensor):
        super().__init__(original)
        self.weight = weight

    def __call__(self, token_emb: torch.Tensor, spans) -> torch.Tensor:
        first = len(self.tokens)
        rows = super().__call__(token_emb, spans)
        for offset, (start, end) in enumerate(spans):
            self.tokens[first + offset] = (token_emb[start:end].float() @ self.weight.T).to(torch.float16)
        return rows

    def order(self, encoded: torch.Tensor) -> list[int]:
        """Like SpanCapture.order, but policies that pool context spans (Local Contextual pools every chunk in
        a window, then keeps the target) may leave captured spans unused."""
        if encoded[:, 2:].abs().max() != 0 or (encoded[:, 0] <= 0).any():
            raise ValueError("A policy changed captured rows beyond selection and normalization")
        ratio = encoded[:, 1].double() / encoded[:, 0].double()
        index = ratio.round()
        if (ratio - index).abs().max() > 1e-3:
            raise ValueError("Captured row indices did not survive encoding")
        order = [int(i) for i in index.tolist()]
        if min(order) < 0 or max(order) >= len(self.tokens):
            raise ValueError("An output row points outside the captured spans")
        return order


@contextmanager
def capture_projected(weight: torch.Tensor):
    capture = ProjectedCapture(encoding_module.pool_spans, weight)
    encoding_module.pool_spans = group_encoding_module.pool_spans = capture
    try:
        yield capture
    finally:
        encoding_module.pool_spans = group_encoding_module.pool_spans = capture.original


def dense_weight(spec: dict) -> torch.Tensor:
    config = read_json(Path(hf_hub_download(spec["name"], "1_Dense/config.json", revision=spec["revision"])))
    if config.get("bias") or config["activation_function"] != "torch.nn.modules.linear.Identity":
        raise ValueError("Expected a bias-free identity Dense projection")
    state = load_file(hf_hub_download(spec["name"], "1_Dense/model.safetensors", revision=spec["revision"]))
    weight = state["linear.weight"].float()
    if tuple(weight.shape) != (config["out_features"], config["in_features"]):
        raise ValueError(f"Unexpected Dense weight shape {tuple(weight.shape)}")
    return weight


@torch.inference_mode()
def query_tokens(encoder: Encoder, texts: list[str], query_length: int, weight: torch.Tensor,
                 batch_size: int) -> dict[str, list[torch.Tensor]]:
    """pylate query encoding: [CLS] [Q] text [SEP] + [MASK] expansion, expansion not attended to."""
    tokenizer = encoder.tokenizer
    marker = tokenizer.convert_tokens_to_ids(QUERY_MARKER)
    mask_id = tokenizer.mask_token_id
    ids = tokenizer(texts, add_special_tokens=True, truncation=True, max_length=query_length - 1)["input_ids"]
    ids = [[row[0], marker, *row[1:]] for row in ids]
    out = {name: [] for name in VARIANTS}
    for start in range(0, len(ids), batch_size):
        batch = ids[start:start + batch_size]
        input_ids = torch.full((len(batch), query_length), mask_id, dtype=torch.long)
        attention = torch.zeros_like(input_ids)
        for i, row in enumerate(batch):
            input_ids[i, :len(row)] = torch.tensor(row)
            attention[i, :len(row)] = 1
        hidden = encoder.model(input_ids=input_ids.to(encoder.device),
                               attention_mask=attention.to(encoder.device))[0].float().cpu()
        vectors = F.normalize(hidden @ weight.T, dim=-1)
        for i, row in enumerate(batch):
            out["primary"].append(vectors[i, :len(row)])
            out["expanded"].append(vectors[i])
    return out


def compare(selection: dict, results: dict) -> dict:
    keys = {policy: choice["variant_id"] for policy, choice in selection.items() if choice["variant_id"] in results}
    contrasts = {}
    for a, b in CONTRASTS:
        if a in keys and b in keys:
            contrasts[f"{a}_minus_{b}"] = {
                variant: {metric: source_paired_bootstrap(results[keys[a]][f"per_query{suffix}"],
                                                          results[keys[b]][f"per_query{suffix}"],
                                                          metric, replicates=RESAMPLES, seed=0)
                          for metric in METRICS}
                for variant, suffix in VARIANTS.items()
            }
    return {"methods": keys, "source_paired_bootstrap": contrasts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--native", type=Path, required=True, help="prepare_conteb.py export with --split test")
    parser.add_argument("--summary", type=Path, default=DEVELOPMENT_SUMMARY, help="MLDR development comparison.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(MAIN_POLICIES))
    parser.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    parser.add_argument("--limit-docs", type=int, help="Smoke/timing run on the first N documents only")
    args = parser.parse_args()
    output = args.out_dir
    spec = MODELS[args.model]

    summary = read_json(args.summary)
    profiles, variants = plan_from_summary(summary)
    selection = profiles[PROFILE]
    requested = {selection[p]["variant_id"]: variants[selection[p]["variant_id"]] for p in args.policies}
    development_encoder = summary["provenance"]["encoder"]
    device = args.device or pick_device()
    torch.manual_seed(0)
    encoder = Encoder(spec["name"], device=device, max_length=development_encoder["max_length"],
                      model_revision=spec["revision"], trust_remote_code=False,
                      document_prompt=DOCUMENT_MARKER, chunk_separator=True)
    if encoder.model.dtype != torch.float32:
        raise ValueError("Expected float32 inference")
    if encoder._document_prefix_ids != (encoder.tokenizer.convert_tokens_to_ids(DOCUMENT_MARKER),):
        raise ValueError("The [D] marker must be a single added token")
    weight = dense_weight(spec)
    for _, config in requested.values():
        config.validate(encoder.max_length)
    native_source = read_json(args.native)["source"]
    dataset = prepare_native(encoder, load_native(args.native), limit_docs=args.limit_docs)
    check_dataset(dataset, native_source)

    run_info = {
        "phase": "colbert-insent-check",
        "model": args.model,
        "scope": "smoke" if args.limit_docs is not None else "evaluation",
        "profile": PROFILE,
        "scoring": "late interaction: sum over query tokens of max(0, max cosine over chunk span tokens)",
        "query_format": {"marker": QUERY_MARKER, "query_length": spec["query_length"],
                         "primary": "expansion rows zero (FlashAttention-2 behaviour)",
                         "expanded": "expansion rows kept (SDPA/eager behaviour)"},
        "document_format": {"marker": DOCUMENT_MARKER, "separator": "[SEP] between chunks",
                            "projection": list(weight.shape), "skiplist": False},
        "dense_weight_sha256": tensor_digest(weight),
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
                         PROJECT / "scripts/run_insent_maxsim.py", PROJECT / "scripts/run_insent_check.py",
                         PROJECT / "scripts/run_covid_qa_transfer.py", PROJECT / "scripts/run_mldr_heldout.py"]
        },
        "encoder": encoder_provenance(encoder),
        "runtime": runtime_provenance(encoder),
        "device": device,
        "dtype": str(encoder.model.dtype),
        "attention": encoder.model.config._attn_implementation,
        "stored_token_dtype": "float16 after projection, normalized in float32 at scoring",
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
    print(f"{args.model} on {dataset.dataset}: {len(dataset.documents)} documents, "
          f"{dataset.coverage['eligible_chunks']} chunks, {len(dataset.queries)} queries; "
          f"running {', '.join(requested)} on {device}", flush=True)

    started = perf_counter()
    queries = query_tokens(encoder, [q.text for q in dataset.queries], spec["query_length"], weight,
                           run_info["query_batch_size"])
    query_seconds = perf_counter() - started
    query_digest = tensor_digest(torch.cat(queries["expanded"]))
    ids = [chunk.chunk_id for doc in dataset.documents for chunk in doc.chunks]
    meter = MeasuredForwards(encoder, ATTENTION_CELLS)
    meter.install()
    try:
        for key, (method, config) in requested.items():
            path = output / "variants" / key / "result.json"
            identity = {"run_identity": run_id, "variant_id": key, "policy": method,
                        "query_tokens_sha256": query_digest}
            if path.exists():
                row = read_json(path)
                if any(row[field] != value for field, value in identity.items()):
                    raise ValueError(f"Cannot resume incompatible result {key}")
                continue
            meter.reset()
            started = perf_counter()
            with capture_projected(weight) as capture:
                encoded = encode_policy(encoder, dataset, method, config)
            order = capture.order(encoded)
            encode_seconds = perf_counter() - started
            chunks = [capture.tokens[i] for i in order]
            del capture, encoded
            started = perf_counter()
            per_variant = {}
            for variant, suffix in VARIANTS.items():
                scores = maxsim_scores(queries[variant], chunks, device)
                per_variant[suffix] = _metric_rows(rank(scores, ids, config.k), dataset, config.k)
            row = identity | meter.statistics | {
                "status": "complete", "effective_config": asdict(config),
                "chunks": len(chunks), "chunk_tokens": sum(len(c) for c in chunks),
                "chunk_tokens_sha256": tensor_digest(torch.cat(chunks)),
                "encode_seconds": encode_seconds, "score_seconds": perf_counter() - started,
                "query_seconds": query_seconds,
                **{f"{metric}{suffix}": mean(r[metric] for r in rows.values())
                   for suffix, rows in per_variant.items() for metric in METRICS},
                **{f"per_query{suffix}": rows for suffix, rows in per_variant.items()},
            }
            atomic_json(path, row)
            print(f"Saved {key}: nDCG@10={row['ndcg@10']:.4f} (expanded {row['ndcg@10_expanded']:.4f}) "
                  f"Recall@10={row['recall@10']:.4f} ({encode_seconds:.1f}s encode)", flush=True)
            del chunks
            gc.collect()
            if device == "mps":
                torch.mps.empty_cache()
    finally:
        meter.close()

    finished = {}
    for policy in POLICIES:
        key = selection[policy]["variant_id"]
        path = output / "variants" / key / "result.json"
        if path.exists():
            row = read_json(path)
            if row["run_identity"] != run_id or row["query_tokens_sha256"] != query_digest:
                raise ValueError(f"Result {key} belongs to a different run")
            finished[key] = row
    complete = all(selection[p]["variant_id"] in finished for p in POLICIES)
    result = {
        "status": "complete" if complete else "partial",
        "run_identity": run_id, "query_tokens_sha256": query_digest,
        "comparison": compare(selection, finished),
        "variants": {key: {k: v for k, v in row.items() if not k.startswith("per_query")}
                     for key, row in finished.items()},
    }
    atomic_json(output / "comparison.json", result)
    for key, row in sorted(finished.items(), key=lambda item: -item[1]["ndcg@10"]):
        print(f"{key:45s} nDCG@10={row['ndcg@10']:.4f} expanded={row['ndcg@10_expanded']:.4f}")
    for name, contrast in result["comparison"]["source_paired_bootstrap"].items():
        ndcg = contrast["primary"]["ndcg@10"]
        if ndcg:
            print(f"{name}: nDCG@10 {ndcg['estimate']:+.4f} {[round(x, 4) for x in ndcg['interval_95']]}")
    print(f"Saved {output / 'comparison.json'} ({result['status']})")


if __name__ == "__main__":
    main()
