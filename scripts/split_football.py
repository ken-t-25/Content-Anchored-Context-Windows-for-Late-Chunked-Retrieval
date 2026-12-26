"""Clean and split the ConTEB Football export into development and held-out documents.

ConTEB publishes Football as one `train` split, so the study makes its own split. Steps:
  1. Drop empty chunks. 224 chunks are empty in both the rewritten and the original text, almost always the last
     chunk of a page that ended before the source's ~10,000-character cap. No query targets one. The study
     loader excludes any document containing an empty chunk, which would otherwise remove 224 of 301 pages.
  2. Deduplicate players. 15 players appear twice, under accented and unaccented IDs (KylianMbappe and
     KylianMbappé). Both copies come from the same original page and were rewritten separately, so each copy's
     chunks are near-duplicate wrong answers for the other copy's queries. Keep the copy with more queries
     (the accented ID on a tie) and drop the other copy with its queries.
  3. Split by document. Every chunk and query of a player goes to one side. Documents are stratified into
     five equal-count bands by wrapped Jina token length. Within a band they are ordered by SHA-256 of
     "<seed>:<doc_id>", and the first round(fraction * n) go to development.

Writes development.json (split "development"), test.json (split "test") and split.json, which records every
dropped chunk, dropped duplicate, band and assignment. Both manifests carry the split record's fingerprint.

Example:
  python scripts/prepare_conteb.py --repo illuin-conteb/football \\
      --revision 2284b321e96bec5cef5d4ca4d3c48adec96a1203 --source-split train \\
      --dataset conteb-football --split full --out results/football/football-full.json
  python scripts/split_football.py --native results/football/football-full.json --out-dir results/football
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latechunk.study_data import fingerprint  # noqa: E402

SOURCE = {"repo": "illuin-conteb/football", "revision": "2284b321e96bec5cef5d4ca4d3c48adec96a1203", "split": "train"}
TOKENIZER = {"name": "jinaai/jina-embeddings-v2-small-en", "revision": "44e7d1d6caec8c883c2d4b207588504d519788d0"}
DEVELOPMENT_FRACTION = 0.4
BANDS = 5
SEED = 0


def player_key(doc_id: str) -> str:
    """Accent- and case-insensitive player name."""
    return unicodedata.normalize("NFKD", doc_id).encode("ascii", "ignore").decode().lower()


def drop_empty_chunks(documents: list[dict], queries: list[dict]) -> tuple[list[dict], list[str]]:
    targets = {chunk_id for query in queries for chunk_id in query["relevance"]}
    dropped, cleaned = [], []
    for doc in documents:
        empty = [chunk["id"] for chunk in doc["chunks"] if not chunk["text"].strip()]
        if targets.intersection(empty):
            raise ValueError(f"A query targets an empty chunk in {doc['id']}")
        dropped.extend(empty)
        cleaned.append(doc | {"chunks": [chunk for chunk in doc["chunks"] if chunk["text"].strip()]})
    return cleaned, dropped


def deduplicate(documents: list[dict], queries: list[dict]) -> tuple[list[str], list[dict]]:
    """Return (kept document IDs, records of dropped duplicates)."""
    count = defaultdict(int)
    for query in queries:
        count[query["source_doc_id"]] += 1
    groups = defaultdict(list)
    for doc in documents:
        groups[player_key(doc["id"])].append(doc["id"])
    kept, dropped = [], []
    for key, ids in groups.items():
        if len(ids) > 2:
            raise ValueError(f"Unexpected group of {len(ids)} copies for {key}")
        # More queries first, then the accented (non-ASCII) ID, then the ID itself for determinism.
        ranked = sorted(ids, key=lambda i: (-count[i], i.isascii(), i))
        kept.append(ranked[0])
        for other in ranked[1:]:
            dropped.append({"dropped": other, "kept": ranked[0], "dropped_queries": count[other],
                            "kept_queries": count[ranked[0]]})
    return kept, dropped


def assign(lengths: dict[str, int], fraction: float, bands: int, seed: int) -> tuple[dict, dict]:
    """Return ({doc_id: "development" | "test"}, {doc_id: band})."""
    ordered = sorted(lengths, key=lambda doc_id: (lengths[doc_id], doc_id))
    band_of = {doc_id: index * bands // len(ordered) for index, doc_id in enumerate(ordered)}
    side = {}
    for band in range(bands):
        members = sorted((d for d in ordered if band_of[d] == band),
                         key=lambda d: hashlib.sha256(f"{seed}:{d}".encode()).hexdigest())
        cut = round(fraction * len(members))
        side.update({d: "development" if i < cut else "test" for i, d in enumerate(members)})
    return side, band_of


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--native", type=Path, required=True, help="Full prepare_conteb.py export of Football")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = {name: args.out_dir / f"{name}.json" for name in ("development", "test", "split")}
    if any(path.exists() for path in paths.values()):
        parser.error(f"Split outputs already exist in {args.out_dir}")

    full = json.loads(args.native.read_text(encoding="utf-8"))
    if full["source"] != SOURCE or full["dataset"] != "conteb-football":
        raise ValueError("Expected the pinned full ConTEB Football export")
    documents, dropped_chunks = drop_empty_chunks(full["documents"], full["queries"])
    kept, duplicates = deduplicate(documents, full["queries"])
    keep = set(kept)
    documents = [doc for doc in documents if doc["id"] in keep]
    queries = [query for query in full["queries"] if query["source_doc_id"] in keep]

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER["name"], revision=TOKENIZER["revision"])
    lengths = {doc["id"]: 2 + sum(len(ids) for ids in tokenizer(
        [chunk["text"] for chunk in doc["chunks"]], add_special_tokens=False)["input_ids"]) for doc in documents}
    side, band_of = assign(lengths, DEVELOPMENT_FRACTION, BANDS, SEED)

    by_side = {name: {doc["id"] for doc in documents if side[doc["id"]] == name} for name in ("development", "test")}
    texts = {name: {query["text"] for query in queries if query["source_doc_id"] in ids} for name, ids in by_side.items()}
    if texts["development"] & texts["test"]:
        raise ValueError("A query text appears on both sides of the split")
    record = {
        "dataset": "conteb-football",
        "source": SOURCE,
        "full_export_fingerprint": fingerprint(full),
        "rule": {"unit": "document", "development_fraction": DEVELOPMENT_FRACTION, "length_bands": BANDS,
                 "band_length": "wrapped Jina token count", "order_within_band": "sha256('<seed>:<doc_id>')",
                 "seed": SEED, "tokenizer": TOKENIZER},
        "dropped_empty_chunks": dropped_chunks,
        "dropped_duplicate_documents": duplicates,
        "documents": {doc_id: {"side": side[doc_id], "band": band_of[doc_id], "wrapped_tokens": lengths[doc_id]}
                      for doc_id in sorted(side)},
        "counts": {name: {"documents": len(ids),
                          "chunks": sum(len(doc["chunks"]) for doc in documents if doc["id"] in ids),
                          "queries": sum(query["source_doc_id"] in ids for query in queries)}
                   for name, ids in by_side.items()},
    }
    split_fingerprint = fingerprint(record)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, ids in by_side.items():
        payload = {"dataset": "conteb-football", "split": name,
                   "source": SOURCE | {"study_split": split_fingerprint},
                   "documents": [doc for doc in documents if doc["id"] in ids],
                   "queries": [query for query in queries if query["source_doc_id"] in ids]}
        with paths[name].open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    with paths["split"].open("x", encoding="utf-8") as handle:
        json.dump(record | {"fingerprint": split_fingerprint}, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"Dropped {len(dropped_chunks)} empty chunks and {len(duplicates)} duplicate documents "
          f"({sum(d['dropped_queries'] for d in duplicates)} queries)")
    for name, counts in record["counts"].items():
        print(f"{name}: {counts['documents']} documents, {counts['chunks']} chunks, {counts['queries']} queries")
    print(f"Split fingerprint {split_fingerprint}")


if __name__ == "__main__":
    main()
