"""Token-level (late-interaction, MaxSim) scoring of the frozen InSeNT checkpoint.

The released illuin-conteb/modernbert-large-insent was trained with loss_type "late_interaction" and
pooling_mode "tokens" (its training_config.yml). Mean-pooled vectors (run_insent_check.py) do not reproduce
the paper, so this script scores the same encoder outputs the way the checkpoint was trained, following the
authors' LateInteractionContextualEmbedder (github.com/illuin-tech/conteb):
  documents  Every policy builds and encodes its inputs exactly as in run_insent_check.py. Instead of the
             mean of each chunk span, the span's token embeddings are kept (prompt and separators excluded).
  queries    "search_query: " + query, encoded alone. The first n rows are dropped, with n counted from the
             document prompt "search_document:" plus [CLS], as the authors do. The final [SEP] is kept.
  score      sum over query tokens of the max cosine over the chunk's tokens. The authors pad chunks with zero
             vectors, so each max is also taken against 0. This is reproduced.

Chunk token rows are captured by replacing pool_spans while a policy is encoded. The replacement returns a
row that encodes the span's index (row[1] / row[0]); every policy only selects, concatenates and normalizes
rows, so the index survives and maps each output chunk to its tokens. Chunks with identical inputs are
encoded once by the grouped policies and share a span. The exact mean of each span is kept as
well, and its normalized digest must equal the vectors_sha256 of the mean-pooled run, when that run is given.

Settings are the overall-profile selections from the Jina MLDR development sweep, unchanged.

Example:
  python scripts/run_insent_maxsim.py --native results/insent/mldr-test.json \
      --mean-run results/insent/mldr-heldout --out-dir results/insent-maxsim/mldr-heldout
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import latechunk.encoding as encoding_module  # noqa: E402
import latechunk.group_encoding as group_encoding_module  # noqa: E402
from latechunk.development_checkpoint import MeasuredForwards, tensor_digest  # noqa: E402
from latechunk.development_data import atomic_json, read_json, sha256_file  # noqa: E402
from latechunk.encoding import Encoder, pick_device  # noqa: E402
from latechunk.study_data import fingerprint, load_native, prepare_native  # noqa: E402
from latechunk.study_experiment import (  # noqa: E402
    POLICIES, _metric_rows, encode_policy, encoder_provenance, runtime_provenance,
)
from scripts.run_covid_qa_transfer import DEVELOPMENT_SUMMARY, PROJECT, plan_from_summary  # noqa: E402
from scripts.run_insent_check import (  # noqa: E402
    DOCUMENT_PROMPT, MAIN_POLICIES, MODEL, MODEL_REVISION, PROFILE, QUERY_PROMPT, check_dataset, compare,
)
from scripts.run_mldr_heldout import ATTENTION_CELLS, METRICS, RESAMPLES  # noqa: E402

TOKEN_BLOCK = 65_536
QUERY_BLOCK = 64


class SpanCapture:
    """Stand-in for pool_spans that records each span's tokens and returns an index-carrying row."""

    def __init__(self, original):
        self.original = original
        self.tokens: list[torch.Tensor] = []
        self.means: list[torch.Tensor] = []

    def __call__(self, token_emb: torch.Tensor, spans) -> torch.Tensor:
        means = self.original(token_emb, spans)  # also validates the spans
        rows = token_emb.new_zeros(len(spans), token_emb.shape[1])
        for row, (start, end) in enumerate(spans):
            rows[row, 0], rows[row, 1] = 1.0, float(len(self.tokens))
            self.tokens.append(token_emb[start:end].to(torch.float16))
            self.means.append(means[row])
        return rows

    def order(self, encoded: torch.Tensor) -> list[int]:
        """Recover the captured span index behind every output row, in chunk order."""
        if encoded[:, 2:].abs().max() != 0 or (encoded[:, 0] <= 0).any():
            raise ValueError("A policy changed captured rows beyond selection and normalization")
        ratio = encoded[:, 1].double() / encoded[:, 0].double()
        index = ratio.round()
        if (ratio - index).abs().max() > 1e-3:
            raise ValueError("Captured row indices did not survive encoding")
        order = [int(i) for i in index.tolist()]
        # Grouped policies encode identical inputs once, so duplicate chunks may share a span.
        if set(order) != set(range(len(self.tokens))):
            raise ValueError("Every captured span must map to at least one output chunk")
        return order


@contextmanager
def capture_spans():
    capture = SpanCapture(encoding_module.pool_spans)
    encoding_module.pool_spans = group_encoding_module.pool_spans = capture
    try:
        yield capture
    finally:
        encoding_module.pool_spans = group_encoding_module.pool_spans = capture.original


def query_tokens(encoder: Encoder, texts: list[str], batch_size: int) -> list[torch.Tensor]:
    tokenizer = encoder.tokenizer
    drop = len(tokenizer(DOCUMENT_PROMPT, add_special_tokens=True)["input_ids"]) - 1
    ids = tokenizer([QUERY_PROMPT + text for text in texts], add_special_tokens=True, truncation=False)["input_ids"]
    encoder._query_mode = True
    try:
        out = []
        for start in range(0, len(ids), batch_size):
            out.extend(encoder.token_embeddings(ids[start:start + batch_size]))
    finally:
        encoder._query_mode = False
    if any(len(row) <= drop for row in out):
        raise ValueError("A query has no tokens left after dropping the prompt rows")
    return [F.normalize(row[drop:], dim=-1) for row in out]


@torch.inference_mode()
def maxsim_scores(queries: list[torch.Tensor], chunks: list[torch.Tensor], device: str) -> torch.Tensor:
    """(n_queries, n_chunks) sum over query tokens of max(0, max cosine over chunk tokens)."""
    owners = torch.cat([torch.full((len(c),), i, dtype=torch.long) for i, c in enumerate(chunks)])
    tokens = torch.cat(chunks)
    scores = torch.empty(len(queries), len(chunks))
    for q0 in range(0, len(queries), QUERY_BLOCK):
        group = queries[q0:q0 + QUERY_BLOCK]
        lengths = [len(q) for q in group]
        q = torch.cat(group).to(device)
        best = torch.zeros(len(q), len(chunks), device=device)  # zero = the authors' padded chunk positions
        for t0 in range(0, len(tokens), TOKEN_BLOCK):
            block = F.normalize(tokens[t0:t0 + TOKEN_BLOCK].to(device, torch.float32), dim=-1)
            owner = owners[t0:t0 + TOKEN_BLOCK].to(device).expand(len(q), -1)
            best.scatter_reduce_(1, owner, q @ block.T, reduce="amax", include_self=True)
        scores[q0:q0 + len(group)] = torch.stack([part.sum(0) for part in best.cpu().split(lengths)])
    return scores


def rank(scores: torch.Tensor, ids: list[str], k: int) -> list[list[str]]:
    top = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :k]
    return [[ids[i] for i in row] for row in top.tolist()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--native", type=Path, required=True, help="prepare_conteb.py export with --split test")
    parser.add_argument("--summary", type=Path, default=DEVELOPMENT_SUMMARY, help="MLDR development comparison.json")
    parser.add_argument("--mean-run", type=Path, help="run_insent_check.py output to check mean-pooled vectors against")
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
    mean_run = None
    if args.mean_run is not None:
        mean_run = read_json(args.mean_run / "run.json")
        if mean_run["fingerprints"] != dataset.fingerprints or mean_run["encoder"] != encoder_provenance(encoder):
            raise ValueError("--mean-run used a different dataset or encoder")

    run_info = {
        "phase": "insent-maxsim",
        "scope": "smoke" if args.limit_docs is not None else "evaluation",
        "profile": PROFILE,
        "scoring": "late interaction: sum over query tokens of max(0, max cosine over chunk span tokens)",
        "query_rows_dropped": len(encoder.tokenizer(DOCUMENT_PROMPT, add_special_tokens=True)["input_ids"]) - 1,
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
                         PROJECT / "scripts/run_insent_check.py", PROJECT / "scripts/run_covid_qa_transfer.py",
                         PROJECT / "scripts/run_mldr_heldout.py"]
        },
        "encoder": encoder_provenance(encoder),
        "runtime": runtime_provenance(encoder),
        "device": device,
        "dtype": str(encoder.model.dtype),
        "stored_token_dtype": "float16, normalized in float32 at scoring",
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
          f"{len(dataset.queries)} queries; MaxSim for {', '.join(requested)} on {device}", flush=True)

    meter = MeasuredForwards(encoder, ATTENTION_CELLS)
    meter.install()
    try:
        started = perf_counter()
        queries = query_tokens(encoder, [q.text for q in dataset.queries], run_info["query_batch_size"])
        query_seconds = perf_counter() - started
        query_digest = tensor_digest(torch.cat(queries))
        ids = [chunk.chunk_id for doc in dataset.documents for chunk in doc.chunks]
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
            with capture_spans() as capture:
                encoded = encode_policy(encoder, dataset, method, config)
            order = capture.order(encoded)
            encode_seconds = perf_counter() - started
            chunks = [capture.tokens[i] for i in order]
            mean_vectors = F.normalize(torch.stack([capture.means[i] for i in order]), dim=-1)
            del capture, encoded
            started = perf_counter()
            scores = maxsim_scores(queries, chunks, device)
            rows = _metric_rows(rank(scores, ids, config.k), dataset, config.k)
            check = {"vectors_sha256": tensor_digest(mean_vectors)}
            if mean_run is not None:
                reference = read_json(args.mean_run / "variants" / key / "result.json")
                check |= {"mean_run_vectors_sha256": reference["vectors_sha256"],
                          "matches_mean_run": check["vectors_sha256"] == reference["vectors_sha256"],
                          "mean_run_ndcg@10": reference["ndcg@10"]}
                if not check["matches_mean_run"]:
                    raise ValueError(f"{key}: captured spans do not reproduce the mean-pooled run's vectors")
            row = identity | meter.statistics | {
                "status": "complete", "effective_config": asdict(config),
                "chunks": len(chunks), "chunk_tokens": sum(len(c) for c in chunks),
                "encode_seconds": encode_seconds, "score_seconds": perf_counter() - started,
                "query_seconds": query_seconds, "mean_pooled_check": check, "per_query": rows,
                **{metric: mean(r[metric] for r in rows.values()) for metric in METRICS},
            }
            atomic_json(path, row)
            print(f"Saved {key}: MaxSim nDCG@10={row['ndcg@10']:.4f} Recall@10={row['recall@10']:.4f} "
                  f"({encode_seconds:.1f}s encode, {row['score_seconds']:.1f}s score)", flush=True)
            del chunks, scores, mean_vectors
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
        "variants": {key: {k: v for k, v in row.items() if k != "per_query"} for key, row in finished.items()},
    }
    atomic_json(output / "comparison.json", result)
    for key, row in sorted(finished.items(), key=lambda item: -item[1]["ndcg@10"]):
        print(f"{key:45s} MaxSim nDCG@10={row['ndcg@10']:.4f} Recall@10={row['recall@10']:.4f}")
    for name, contrast in result["comparison"]["source_paired_bootstrap"].items():
        ndcg = contrast["ndcg@10"]
        if ndcg:
            print(f"{name}: nDCG@10 {ndcg['estimate']:+.4f} {[round(x, 4) for x in ndcg['interval_95']]}")
    print(f"Saved {output / 'comparison.json'} ({result['status']})")


if __name__ == "__main__":
    main()
