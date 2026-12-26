"""Select complete native MLDR train documents for correctness-only runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path
from statistics import median, quantiles
from types import SimpleNamespace

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latechunk.study_data import load_native, prepare_native
from latechunk.study_experiment import write_new_json

MODEL = "jinaai/jina-embeddings-v2-small-en"
REVISION = "44e7d1d6caec8c883c2d4b207588504d519788d0"
SEED = "csc2508-mldr-smoke-v1"
MODEL_LIMIT = 8192


def rank(value: str) -> str:
    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def distribution(values):
    return {"min": min(values), "median": median(values), "p95": quantiles(values, n=20, method="inclusive")[18],
            "max": max(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.source.read_text(encoding="utf-8"))
    if source["split"] != "train" or source["source"]["split"] != "train" or not source["source"]["repo"].endswith("/mldr-conteb-train"):
        raise ValueError("Only the published MLDR training export is accepted")
    docs = {doc["id"]: doc for doc in source["documents"]}
    queries = defaultdict(list)
    for query in source["queries"]:
        queries[query["source_doc_id"]].append(query)
    candidates = [key for key in docs if queries[key]]
    sizes = {key: sum(len(chunk["text"]) for chunk in docs[key]["chunks"]) for key in candidates}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    specials = len(tokenizer.build_inputs_with_special_tokens([]))

    @cache
    def lengths(doc_id):
        tokens = tokenizer([chunk["text"] for chunk in docs[doc_id]["chunks"]], add_special_tokens=False,
                           truncation=False, verbose=False)["input_ids"]
        return tuple(map(len, tokens))

    def wrapped(doc_id):
        return sum(lengths(doc_id)) + specials

    chosen = {}

    def choose(label, count, lower, upper, target):
        # Character length provides cheap candidate ordering, then the tokenizer checks exact bounds.
        if count <= 0:
            return
        selected = 0
        ordered = sorted(candidates, key=lambda key: (abs(sizes[key] - 4.6 * target), rank(key)))
        for doc_id in ordered[:1500]:
            if doc_id in chosen:
                continue
            tokens = lengths(doc_id)
            if tokens and min(tokens) > 0 and lower <= sum(tokens) + specials <= upper:
                chosen[doc_id] = label
                selected += 1
                if selected == count:
                    break

    choose("extended", 1, 4100, 5700, 4350)
    choose("long", 3, 1801, 3200, 2100)
    choose("short", 4, 1, 1024, 960)
    choose("medium", 30 - len(chosen), 1025, 1800, 1290)
    choose("fill", 30 - len(chosen), 1, 3500, 1400)
    if len(chosen) != 30 or "extended" not in chosen.values():
        raise RuntimeError(f"Could not construct the requested length-stratified sample: {list(chosen.values())}")
    eligible = list(chosen)
    choose("overflow", 1, MODEL_LIMIT + 1, 12000, 8320)
    overflow = [key for key, band in chosen.items() if band == "overflow"]
    if len(overflow) != 1:
        raise RuntimeError("Could not select a real rejected document for the common eligibility check")

    edit_docs = sorted((key for key in eligible if wrapped(key) > 1024 and len(lengths(key)) >= 5),
                       key=lambda key: (wrapped(key), rank(key)))[:2]
    if len(edit_docs) != 2:
        raise RuntimeError("Need two eligible long documents with distinct early, middle and late chunk positions")
    probe_docs = [next(key for key in eligible if chosen[key] == "extended"), edit_docs[0]]
    judged = list(dict.fromkeys([*probe_docs, *edit_docs, *eligible]))[:8]
    selected_queries = {key: min(queries[key], key=lambda query: rank(query["id"])) for key in [*judged, *overflow]}

    def save(name, doc_ids):
        path = args.out_dir / name
        doc_ids = list(doc_ids)
        write_new_json(path, {"dataset": source["dataset"], "split": "train", "source": source["source"],
                              "documents": [docs[key] for key in doc_ids],
                              "queries": [selected_queries[key] for key in doc_ids if key in selected_queries]})
        return path

    main_path = save("mldr-train-smoke.json", chosen)
    save("mldr-train-edits.json", edit_docs)
    save("mldr-train-cap-probe.json", probe_docs)

    # Compare the native study loader with independent source-tokenization and source qrels.
    study = prepare_native(SimpleNamespace(tokenizer=tokenizer, max_length=MODEL_LIMIT), load_native(main_path))
    if set(study.coverage["excluded_documents"]) != set(overflow) or len(study.queries) != 8:
        raise AssertionError(study.coverage)
    for doc in study.documents:
        raw = sorted(docs[doc.doc_id]["chunks"], key=lambda chunk: int(chunk["id"].rsplit("_", 1)[1]))
        assert tuple(c.chunk_id for c in doc.chunks) == tuple(c["id"] for c in raw)
        assert tuple(c.text for c in doc.chunks) == tuple(c["text"] for c in raw)
        for native, (start, end) in zip(doc.chunks, doc.chunked.spans, strict=True):
            source_tokens = tokenizer(native.text, add_special_tokens=False, truncation=False)["input_ids"]
            assert tuple(source_tokens) == native.token_ids == tuple(doc.chunked.input_ids[start:end])
    for query in study.queries:
        original = selected_queries[query.source_doc_id]
        assert query.query_id == original["id"] and query.relevance == original["relevance"]
        assert all(chunk_id.rsplit("_", 1)[0] == query.source_doc_id for chunk_id in query.relevance)

    details = {key: {"stratum": label, "chunks": len(lengths(key)), "wrapped_tokens": wrapped(key),
                     "chunk_token_lengths": list(lengths(key))} for key, label in chosen.items()}
    write_new_json(args.out_dir / "data-audit.json", {
        "source": source["source"], "source_documents": len(docs),
        "source_chunks": sum(len(doc["chunks"]) for doc in docs.values()), "source_queries": len(source["queries"]),
        "sampler_seed": SEED, "coverage": study.coverage, "fingerprints": study.fingerprints,
        "eligible_chunks_per_document": distribution([len(lengths(key)) for key in eligible]),
        "eligible_wrapped_tokens_per_document": distribution([wrapped(key) for key in eligible]),
        "eligible_native_chunk_tokens": distribution([length for key in eligible for length in lengths(key)]),
        "eligible_documents_over_cap": {str(cap): sum(wrapped(key) > cap for key in eligible) for cap in (1024, 2048, 4096)},
        "eligible_chunks_over_1024_wrapped": sum(length + specials > 1024 for key in eligible for length in lengths(key)),
        "documents": details, "edit_document_ids": edit_docs, "cap_probe_document_ids": probe_docs,
        "native_ids_order_qrels_and_pooling_spans_verified": True,
    })
    print(f"Selected {len(eligible)} eligible documents, {study.coverage['eligible_chunks']} chunks, and {len(study.queries)} queries")


if __name__ == "__main__":
    main()
