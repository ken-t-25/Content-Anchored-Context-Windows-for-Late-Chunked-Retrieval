"""Evaluate archived MLDR train rankings without running an encoder or retrieval."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
import json
from math import fsum, isclose, log1p
from pathlib import Path
from random import Random
import re
from statistics import mean, median
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latechunk.development_data import REPO, REVISION, sha256_file
from latechunk.retrieval import ndcg_at_k, recall_at_k
from latechunk.study_data import fingerprint, load_native
from latechunk.study_experiment import source_paired_bootstrap


ROOT = Path("results/research-integration")
REPLICATES = 5000
SEED = 0
REVIEW_PER_DIRECTION = 75
NDCG = "ndcg@10"
RECALL = "recall@10"
LEXICAL_GROUPS = ("0-25%", "25-50%", "50-75%", "75-100%")
WORD = re.compile(r"[^\W_]+")
# Reproduce the previous local lexical-coverage diagnostic.
STOPWORDS = frozenset(
    "a about after again all am an and any are as at be been before being between both but by can could "
    "did do does doing for from had has have having he her here hers him his how i if in into is it its "
    "just me more most my no nor not of on once only or other our out over own same she so some such than "
    "that the their them then there these they this those through to too under until up us very was we "
    "were what when where which while who whom why will with would you your s t".split()
)
# Transcribed from the previously observed Colab completion output. Only these
# displayed aggregate fields are available for the two settings.
COLAB_LOG_SUMMARIES = {
    "long_late-cap2048-overlap256": {NDCG: 0.707003, RECALL: 0.850802, "encode_seconds": 1075.8},
    "long_late-cap2048-overlap512": {NDCG: 0.708972, RECALL: 0.852429, "encode_seconds": 1174.9},
}


@dataclass(frozen=True)
class Competition:
    labeled_rank: int | None
    best_same_document_competitor_id: str | None
    best_same_document_competitor_rank: int | None
    same_document_non_labeled_count: int

    @property
    def document_hit_at_1(self) -> bool:
        return self.labeled_rank == 1 or self.best_same_document_competitor_rank == 1

    @property
    def document_hit_at_10(self) -> bool:
        return self.labeled_rank is not None or self.best_same_document_competitor_rank is not None

    @property
    def rank_margin(self) -> int | None:
        if self.labeled_rank is None or self.best_same_document_competitor_rank is None:
            return None
        return self.best_same_document_competitor_rank - self.labeled_rank


def analyze_ranking(ranking: list[str], positive: str, owners: dict[str, str]) -> Competition:
    """Inspect the first ten saved chunks using the positive chunk's owner."""
    source = owners[positive]
    competitors = []
    labeled_rank = None
    for position, chunk in enumerate(ranking[:10], 1):
        if chunk == positive:
            labeled_rank = position
        elif owners[chunk] == source:
            competitors.append((position, chunk))
    best_rank, best_id = competitors[0] if competitors else (None, None)
    return Competition(labeled_rank, best_id, best_rank, len(competitors))


def summarize_competition(rows: list[Competition]) -> dict:
    margins = [row.rank_margin for row in rows if row.rank_margin is not None]
    above = sum(value < 0 for value in margins)
    hits = sum(row.labeled_rank is not None for row in rows)
    return {
        "queries": len(rows),
        "mean_same_document_non_labeled_at_10": mean(row.same_document_non_labeled_count for row in rows),
        "fraction_top_1_same_document_non_labeled": mean(row.best_same_document_competitor_rank == 1 for row in rows),
        "fraction_labeled_in_top_10_with_same_document_above": above / len(rows),
        "fraction_same_document_above_given_labeled_hit_at_10": above / hits if hits else None,
        "fraction_document_hit_but_labeled_miss_at_10": mean(
            row.document_hit_at_10 and row.labeled_rank is None for row in rows
        ),
        "rank_margin_observed_queries": len(margins),
        "mean_competitor_rank_minus_labeled_rank": mean(margins) if margins else None,
        "median_competitor_rank_minus_labeled_rank": median(margins) if margins else None,
        "similarity_margin_observed_queries": 0,
    }


def terms(text: str) -> set[str]:
    return set(WORD.findall(text.casefold())) - STOPWORDS


def lexical_group(coverage: float) -> str:
    return LEXICAL_GROUPS[sum(coverage > threshold for threshold in (0.25, 0.50, 0.75))]


def lexical_coverage(queries, positives, chunks: dict[str, str]) -> dict[str, float]:
    query_terms = {query.query_id: terms(query.text) for query in queries}
    vocabulary = set().union(*query_terms.values())
    frequency = Counter()
    for chunk_text in chunks.values():
        frequency.update(terms(chunk_text) & vocabulary)
    idf = {
        term: log1p((len(chunks) - frequency[term] + 0.5) / (frequency[term] + 0.5))
        for term in vocabulary
    }
    coverage = {}
    for query_id, words in query_terms.items():
        total = fsum(idf[term] for term in words)
        matched = words & terms(chunks[positives[query_id]])
        coverage[query_id] = fsum(idf[term] for term in matched) / total if total else 0.0
    return coverage


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_archive(archive_path: Path):
    with ZipFile(archive_path) as archive:
        run, index, comparison = (
            json.loads(archive.read(name)) for name in ("run.json", "data-index.json", "comparison.json")
        )
        prefix = "variants/"
        suffix = "/result.json"
        paths = [name for name in archive.namelist() if name.startswith(prefix) and name.endswith(suffix)]
        results = {name[len(prefix):-len(suffix)]: json.loads(archive.read(name)) for name in paths}
    require(len(paths) == len(results) == comparison["completed_variants"], "Archive result count mismatch")
    require(set(results) == {row["variant_id"] for row in comparison["variants"]}, "Comparison result IDs mismatch")
    return run, index, comparison, results


def verify_inputs(native_path: Path, run: dict, index: dict, results: dict):
    require(run["dataset"] == index["source"] == {"repo": REPO, "revision": REVISION, "split": "train"},
            "Expected the pinned MLDR train export")
    native = load_native(native_path)
    coverage = index["coverage"]
    hashes = run["fingerprints"]
    require(native.split == index["split"] == "train" and native.dataset == index["dataset"] == "conteb-mldr",
            "Unexpected native dataset or split")
    require(native.input_fingerprint == hashes["source"] and hashes == index["fingerprints"]
            and run["coverage"] == coverage, "Mismatched corpus provenance")
    documents = [doc for doc in native.documents if doc.doc_id not in coverage["excluded_documents"]]
    require(len(documents) == len(index["documents"]) == coverage["eligible_documents"],
            "Eligible document count mismatch")
    owners, chunks = {}, {}
    for doc, indexed in zip(documents, index["documents"], strict=True):
        require(doc.doc_id == indexed["doc_id"] and [key for key, _ in doc.chunks] == indexed["chunk_ids"],
                f"Chunk IDs or order differ for document {doc.doc_id}")
        for chunk, text in doc.chunks:
            owners[chunk] = doc.doc_id
            chunks[chunk] = text
    require(len(chunks) == coverage["eligible_chunks"], "Candidate chunk count mismatch")
    queries = [query for query in native.queries if query.query_id not in coverage["excluded_queries"]]
    require(len(queries) == coverage["eligible_queries"] and [asdict(q) for q in queries] == index["queries"],
            "Query IDs, text, source IDs or qrels differ from the ordered index")
    require(fingerprint([(q.query_id, q.text, q.source_doc_id) for q in queries]) == hashes["queries"]
            and fingerprint([(q.query_id, q.relevance) for q in queries]) == hashes["qrels"],
            "Query or qrel fingerprint mismatch")
    positives = {}
    for query in queries:
        require(len(query.relevance) == 1, f"Expected a single qrel for {query.query_id}")
        (positive, grade), = query.relevance.items()
        require(grade == 1 and owners.get(positive) == query.source_doc_id,
                f"Positive chunk or source document mismatch for {query.query_id}")
        positives[query.query_id] = positive
    plan = {row["variant_id"]: row for row in run["planned_variants"]}
    identity = fingerprint(run)
    diagnostics = {}
    for key, result in results.items():
        require(all(result[field] == plan[key][field] for field in ("variant_id", "policy", "config")),
                f"Configuration mismatch for {key}")
        require(result["status"] == "complete" and result["run_identity"] == identity
                and result["fingerprints"] == hashes and result["coverage"] == coverage
                and result["encoder"] == run["encoder"] and result["chunks"] == len(chunks)
                and result["base_study_config"] == run["base_study_config"]
                and result["effective_config"] == run["base_study_config"] | plan[key]["config"],
                f"Run identity mismatch for {key}")
        rows = result["per_query"]
        require(rows.keys() == positives.keys(), f"Query population mismatch for {key}")
        diagnostics[key] = {}
        for query in queries:
            query_id = query.query_id
            row = rows[query_id]
            ranking = row["ranking"]
            require(row["source_doc_id"] == query.source_doc_id
                    and len(ranking) == len(set(ranking)) == 10 and all(chunk in owners for chunk in ranking),
                    f"Ranking or source mismatch for {key} / {query_id}")
            require(isclose(row[NDCG], ndcg_at_k(ranking, query.relevance, 10), abs_tol=1e-12)
                    and isclose(row[RECALL], recall_at_k(ranking, query.relevance, 10), abs_tol=1e-12),
                    f"Official per-query metric mismatch for {key} / {query_id}")
            diagnostics[key][query_id] = analyze_ranking(ranking, positives[query_id], owners)
        for metric in (NDCG, RECALL):
            require(isclose(result[metric], mean(row[metric] for row in rows.values()), abs_tol=1e-12),
                    f"Aggregate {metric} mismatch for {key}")
    return queries, positives, owners, chunks, diagnostics


def overview_rows(run: dict, results: dict, diagnostics: dict):
    for plan in run["planned_variants"]:
        key = plan["variant_id"]
        if key not in results and key not in COLAB_LOG_SUMMARIES:
            continue
        archived = key in results
        result = results[key] if archived else COLAB_LOG_SUMMARIES[key]
        config = plan["config"]
        rows = list(diagnostics[key].values()) if archived else []
        yield {
            "variant_id": key,
            "policy": plan["policy"],
            "evidence": "archived_per_query" if archived else "colab_completion_log_only",
            "context_cap": config.get("context_cap"),
            "overlap": config.get("overlap"),
            "anchor_k": config.get("anchor_k"),
            "anchor_prefix": config.get("anchor_prefix"),
            "queries_verified": len(rows) if archived else None,
            "chunks_verified": result.get("chunks"),
            "ndcg_at_10": result[NDCG],
            "recall_at_10": result[RECALL],
            "encode_seconds": result["encode_seconds"],
            "input_tokens": result.get("input_tokens"),
            "document_hit_at_1": mean(row.document_hit_at_1 for row in rows) if archived else None,
            "document_hit_at_10": mean(row.document_hit_at_10 for row in rows) if archived else None,
            "chunk_hit_at_1": mean(row.labeled_rank == 1 for row in rows) if archived else None,
            "chunk_hit_at_10": mean(row.labeled_rank is not None for row in rows) if archived else None,
        }


def lexical_rows(results, diagnostics, coverage):
    total = len(coverage)
    for group in LEXICAL_GROUPS:
        keys = [key for key, value in coverage.items() if lexical_group(value) == group]
        ndcg = {variant: mean(result["per_query"][key][NDCG] for key in keys)
                for variant, result in results.items()}
        for variant, result in results.items():
            yield {
                "lexical_coverage_group": group,
                "queries_in_group": len(keys),
                "percent_of_queries": 100 * len(keys) / total,
                "variant_id": variant,
                "policy": result["policy"],
                "ndcg_at_10": ndcg[variant],
                "document_hit_at_10": mean(diagnostics[variant][key].document_hit_at_10 for key in keys),
                "independent_minus_full_late_ndcg_at_10": ndcg["naive"] - ndcg["late"],
                "content_anchored_minus_full_late_ndcg_at_10":
                    ndcg[variant] - ndcg["late"] if result["policy"] == "content_anchored" else None,
            }


def compare_bootstrap(results: dict, comparison: dict):
    pairs = [("naive", "late", "independent_vs_full_late")]
    for key, row in results.items():
        if row["policy"] == "local_contextual":
            pairs.append((key, "late", "local_contextual_vs_full_late"))
        if row["policy"] != "content_anchored":
            continue
        pairs.append((key, "late", "anchored_vs_full_late"))
        cap = row["config"]["context_cap"]
        selected = comparison["profiles"][str(cap)]["selected"]["long_late"]["variant_id"]
        for base, baseline in results.items():
            if baseline["config"].get("context_cap") != cap:
                continue
            if baseline["policy"] == "long_late":
                role = "archived_selected" if base == selected else "other_archived_overlap"
                pairs.append((key, base, f"anchored_vs_matched_long_late_{role}"))
            elif baseline["policy"] == "sticky":
                pairs.append((key, base, "anchored_vs_matched_sticky"))
    for treatment, baseline, contrast in pairs:
        interval = source_paired_bootstrap(
            results[treatment]["per_query"], results[baseline]["per_query"], NDCG,
            replicates=REPLICATES, seed=SEED,
        )
        require(interval is not None, f"Bootstrap needs multiple matched source documents for {contrast}")
        low, high = interval["interval_95"]
        yield {
            "contrast": contrast,
            "treatment_variant": treatment,
            "baseline_variant": baseline,
            "mean_ndcg_at_10_difference": interval["estimate"],
            "ci95_lower": low,
            "ci95_upper": high,
            "interval_excludes_zero": low > 0 or high < 0,
            "source_documents": interval["sources"],
            "resamples": interval["replicates"],
            "seed": interval["seed"],
        }


def review_rows(queries, positives, owners, chunks, results, diagnostics, coverage):
    independent, late = (results[key]["per_query"] for key in ("naive", "late"))
    rng = Random(SEED)
    selected = []
    for direction in (1, -1):
        candidates = []
        for query in queries:
            key = query.query_id
            gap = independent[key][NDCG] - late[key][NDCG]
            winner, loser = ("naive", "late") if direction == 1 else ("late", "naive")
            if direction * gap < 0.30 or diagnostics[winner][key].labeled_rank is None:
                continue
            priority = diagnostics[loser][key].best_same_document_competitor_rank
            if priority is not None:
                candidates.append((priority != 1, -abs(gap), rng.random(), query, winner))
        for _, _, _, query, winner in sorted(candidates)[:REVIEW_PER_DIRECTION]:
            selected.append((query, winner))
    require(len(selected) == 2 * REVIEW_PER_DIRECTION, "Insufficient manual-review candidates")
    for query, winner in selected:
        key, source = query.query_id, query.source_doc_id
        positive = positives[key]
        positions = [{chunk: i for i, chunk in enumerate(rows[key]["ranking"], 1)}
                     for rows in (independent, late)]
        union = positions[0].keys() | positions[1].keys()
        candidates = [chunk for chunk in union if owners[chunk] == source and chunk != positive]
        for candidate in sorted(candidates, key=lambda chunk: (min(p.get(chunk, 11) for p in positions), chunk)):
            yield {
                "query_id": key,
                "query_text": query.text,
                "labeled_source_document_id": source,
                "labeled_chunk_id": positive,
                "labeled_chunk_text": chunks[positive],
                "competing_source_document_id": owners[candidate],
                "competing_chunk_id": candidate,
                "competing_chunk_text": chunks[candidate],
                "higher_ndcg_strategy": winner,
                "lexical_coverage": coverage[key],
                "independent_ndcg_at_10": independent[key][NDCG],
                "full_late_ndcg_at_10": late[key][NDCG],
                "independent_minus_full_late_ndcg_at_10": independent[key][NDCG] - late[key][NDCG],
                "independent_labeled_rank": positions[0].get(positive),
                "full_late_labeled_rank": positions[1].get(positive),
                "independent_competing_rank": positions[0].get(candidate),
                "full_late_competing_rank": positions[1].get(candidate),
                "independent_labeled_similarity": None,
                "full_late_labeled_similarity": None,
                "independent_competing_similarity": None,
                "full_late_competing_similarity": None,
                "review_status": "unreviewed",
            }


def write_csv(path: Path, rows) -> None:
    iterator = iter(rows)
    first = next(iterator)
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(iterator)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "mldr-colab/mldr-gpu-results-13-of-27.zip")
    parser.add_argument("--native", type=Path, default=ROOT / "mldr-smoke/mldr-train-source.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new diagnostics output directory.")
    run, index, comparison, results = load_archive(args.archive)
    queries, positives, owners, chunks, diagnostics = verify_inputs(args.native, run, index, results)
    print(f"Verified {len(results)} rankings over {len(queries):,} queries and {len(chunks):,} candidate chunks.",
          flush=True)
    coverage = lexical_coverage(queries, positives, chunks)
    print("Lexical groups:", dict(Counter(map(lexical_group, coverage.values()))), flush=True)
    overview = list(overview_rows(run, results, diagnostics))
    lexical = list(lexical_rows(results, diagnostics, coverage))
    competition = [{"variant_id": key, "policy": results[key]["policy"],
                    **summarize_competition(list(rows.values()))} for key, rows in diagnostics.items()]
    reviews = list(review_rows(queries, positives, owners, chunks, results, diagnostics, coverage))
    bootstrap = []
    for row in compare_bootstrap(results, comparison):
        bootstrap.append(row)
        print(f"Bootstrap {len(bootstrap)}: {row['treatment_variant']} / {row['baseline_variant']}", flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in (
        ("metrics", overview),
        ("lexical_coverage", lexical),
        ("bootstrap", bootstrap),
        ("same_document_competition", competition),
        ("manual_review_candidates", reviews),
    ):
        write_csv(args.out / f"{name}.csv", rows)
    write_csv(args.out / "same_document_competition_per_query.csv", (
        {"variant_id": key, "query_id": query, "source_document_id": owners[positives[query]],
         "labeled_chunk_id": positives[query], "lexical_coverage": coverage[query],
         **asdict(row), "competitor_rank_minus_labeled_rank": row.rank_margin}
        for key, rows in diagnostics.items() for query, row in rows.items()
    ))
    print(f"Manual review: {len({row['query_id'] for row in reviews})} queries, {len(reviews)} competitor rows.")
    print(f"Input SHA256: archive {sha256_file(args.archive)}; native {sha256_file(args.native)}")
    print(f"Run identity: {fingerprint(run)}")
    print(f"Wrote diagnostics to {args.out}")


if __name__ == "__main__":
    main()
