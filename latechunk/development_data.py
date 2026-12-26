"""Persist and lazily reload the aligned MLDR development inputs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from statistics import quantiles
from types import SimpleNamespace

import numpy as np

from .anchored import AnchoredChunk
from .chunking import ChunkedDoc
from .encoding import _template_special_counts
from .study_data import StudyDataset, StudyDocument, StudyQuery, fingerprint, load_native, prepare_native


REPO = "illuin-conteb/mldr-conteb-train"
REVISION = "b2748b9afe9949898cf477563d76b46d4539c3ea"
TRAIN_COUNTS = (9362, 279572, 9362)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(path.suffix + ".part")
    with staging.open("w", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, allow_nan=False, indent=2)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(staging, path)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def distribution(values: list[int]) -> dict:
    if not values:
        return {"count": 0}
    p50, p95, p99 = (values[0],) * 3 if len(values) == 1 else (
        quantiles(values, n=100, method="inclusive")[i - 1] for i in (50, 95, 99)
    )
    return {"count": len(values), "min": min(values), "p50": p50, "p95": p95, "p99": p99, "max": max(values)}


def _checked_native(source: Path):
    # Check the export provenance before the study loader constructs any retrieval units.
    with source.open(encoding="utf-8") as stream:
        header = stream.read(4096).split('"documents"', 1)[0].rstrip().rstrip(",")
    try:
        provenance = json.loads(header + "}")["source"]
    except (ValueError, KeyError) as exc:
        raise ValueError("Expected the pinned prepare_conteb.py MLDR train export") from exc
    if provenance != {"repo": REPO, "revision": REVISION, "split": "train"}:
        raise ValueError("Expected the pinned published MLDR train split")
    native = load_native(source)
    counts = (len(native.documents), sum(len(doc.chunks) for doc in native.documents), len(native.queries))
    if native.split != "train" or native.dataset != "conteb-mldr" or counts != TRAIN_COUNTS:
        raise ValueError(f"Expected full train counts {TRAIN_COUNTS}, got {counts}")
    return native, provenance


def prepare_development_data(source: Path, root: Path, tokenizer, *, max_length: int) -> dict:
    """Run common eligibility once and write compact token IDs for bounded-memory encoding."""
    identity = {"source_file_sha256": sha256_file(source), "max_length": max_length,
                "tokenizer_sha256": fingerprint(tokenizer.backend_tokenizer.to_str())}
    index_path = root / "data-index.json"
    token_path = root / "document-tokens.npy"
    if index_path.exists():
        existing = read_json(index_path)
        if existing["identity"] != identity or not token_path.is_file() or sha256_file(token_path) != existing["token_file_sha256"]:
            raise ValueError("Prepared corpus checkpoint identity or token file mismatch")
        return existing

    native, source_provenance = _checked_native(source)
    prepared = prepare_native(SimpleNamespace(tokenizer=tokenizer, max_length=max_length), native)
    if not prepared.documents or not prepared.queries:
        raise ValueError("The common MLDR eligibility policy left no documents or queries")
    root.mkdir(parents=True, exist_ok=True)
    temporary = token_path.with_suffix(".npy.part")
    total = sum(len(doc.chunked.input_ids) for doc in prepared.documents)
    token_array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.int32, shape=(total,))
    entries, cursor = [], 0
    chunk_lengths = []
    max_neighborhood = 0
    specials = sum(_template_special_counts(tokenizer))
    for doc in prepared.documents:
        ids = doc.chunked.input_ids
        tokens = [end - start for start, end in doc.chunked.spans]
        chunk_lengths.extend(tokens)
        max_neighborhood = max(max_neighborhood, *(sum(tokens[max(i - 1, 0):i + 2]) + specials for i in range(len(tokens))))
        token_array[cursor:cursor + len(ids)] = ids
        entries.append({"doc_id": doc.doc_id, "offset": cursor, "wrapped_tokens": len(ids),
                        "spans": doc.chunked.spans, "chunk_ids": [chunk.chunk_id for chunk in doc.chunks]})
        cursor += len(ids)
    token_array.flush()
    del token_array
    os.replace(temporary, token_path)
    document_lengths = [entry["wrapped_tokens"] for entry in entries]
    result = {
        "identity": identity, "source": source_provenance, "dataset": prepared.dataset, "split": prepared.split,
        "coverage": prepared.coverage, "fingerprints": prepared.fingerprints, "token_file_sha256": sha256_file(token_path),
        "document_length": distribution(document_lengths), "chunk_length": distribution(chunk_lengths),
        "chunks_per_document": distribution([len(entry["chunk_ids"]) for entry in entries]),
        "query_length": distribution([len(tokenizer(q.text, truncation=False)["input_ids"]) for q in prepared.queries]),
        "documents_above_context_cap": {str(cap): sum(length > cap for length in document_lengths) for cap in (1024, 2048, 4096)},
        "max_wrapped_radius_one_neighborhood": max_neighborhood,
        "max_wrapped_independent_with_64_token_prefix": max(chunk_lengths) + specials + 64,
        "documents": entries,
        "queries": [{"query_id": q.query_id, "text": q.text, "source_doc_id": q.source_doc_id, "relevance": q.relevance}
                    for q in prepared.queries],
    }
    atomic_json(index_path, result)
    return result


class DevelopmentCorpus:
    def __init__(self, source: Path, root: Path, index: dict):
        native, _ = _checked_native(source)
        if native.input_fingerprint != index["fingerprints"]["source"]:
            raise ValueError("Source manifest differs from the eligibility checkpoint")
        self._native = {doc.doc_id: doc for doc in native.documents}
        self._tokens = np.load(root / "document-tokens.npy", mmap_mode="r", allow_pickle=False)
        self.index = index
        self.queries = tuple(StudyQuery(**query) for query in index["queries"])

    def document(self, position: int) -> StudyDocument:
        row = self.index["documents"][position]
        source = self._native[row["doc_id"]]
        start = row["offset"]
        ids = self._tokens[start:start + row["wrapped_tokens"]].tolist()
        spans = [tuple(span) for span in row["spans"]]
        chunks = tuple(AnchoredChunk(key, text, tuple(ids[a:b]))
                       for (key, text), (a, b) in zip(source.chunks, spans, strict=True))
        assert [c.chunk_id for c in chunks] == row["chunk_ids"]
        chunked = ChunkedDoc(source.doc_id, ids, spans, [chunk.text for chunk in chunks])
        return StudyDocument(source.doc_id, source.title, chunks, chunked)

    def study(self, documents=()) -> StudyDataset:
        return StudyDataset(self.index["dataset"], self.index["split"], "chunk", tuple(documents), self.queries,
                            self.index["coverage"], self.index["fingerprints"])
