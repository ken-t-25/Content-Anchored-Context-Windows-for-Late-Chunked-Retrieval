"""Development-only experiments for directional rescoring and adaptive grouping."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from math import isfinite
from statistics import mean
from time import perf_counter

import torch

from .anchored import _plan
from .dependency import BoundaryRule, DependencyGroups, features, fit_weights, plan_dependency
from .directional import DirectionalIndex, directional_gain
from .encoding import _template_special_counts, _validate_batch_size
from .group_encoding import encode_group_inputs, group_input
from .study_data import StudyDataset
from .study_experiment import StudyConfig, _metric_rows, _rank, encode_policy, source_paired_bootstrap


@dataclass(frozen=True)
class Settings:
    cap: int = 1024
    batch_size: int = 4
    query_batch: int = 16
    weight: float = 1.0
    neighbor_weight: float = .5
    cache_size: int = 4096
    rule: BoundaryRule = BoundaryRule()

    def validate(self, encoder):
        _validate_batch_size(self.batch_size)
        _validate_batch_size(self.query_batch)
        if not sum(_template_special_counts(encoder.tokenizer)) < self.cap <= encoder.max_length:
            raise ValueError("Invalid context cap")
        if self.cache_size < 0 or not isfinite(self.weight) or self.weight < 0 or not 0 <= self.neighbor_weight <= 1:
            raise ValueError("Invalid cache size or reranking weights")


def check_split(evaluation: StudyDataset, fit: StudyDataset | None):
    for dataset in (evaluation, fit):
        if dataset is None:
            continue
        if dataset.split != "train" or dataset.level != "chunk" or not dataset.queries:
            raise ValueError("A nonempty, native train split is required")
    if fit is None:
        return
    if fit.dataset != evaluation.dataset:
        raise ValueError("Different fit and evaluation datasets")
    for field, keys in (
        ("document", lambda d: {r.doc_id for r in d.documents}),
        ("chunk", lambda d: {c.chunk_id for r in d.documents for c in r.chunks}),
        ("query", lambda d: {q.query_id for q in d.queries}),
        ("query text", lambda d: {" ".join(q.text.casefold().split()) for q in d.queries}),
    ):
        if keys(fit) & keys(evaluation):
            raise ValueError(f"Fit/evaluation overlap in {field}")


def training_pairs(dataset, encoder, cap):
    """Use labels ONLY on fitting sources. Yield native left/right order and target row."""
    if dataset.split != "train" or dataset.level != "chunk":
        raise ValueError("Use only native training data for fitting")
    docs = {d.doc_id: d.chunks for d in dataset.documents}
    specials = sum(_template_special_counts(encoder.tokenizer))
    for qi, query in enumerate(dataset.queries):
        chunks = docs[query.source_doc_id]
        for i, target in enumerate(chunks):
            if query.relevance.get(target.chunk_id, 0) <= 0:
                continue
            for j in (i-1, i+1):
                if 0 <= j < len(chunks):
                    pair = (chunks[min(i,j)], chunks[max(i,j)])
                    if sum(len(c.token_ids) for c in pair) + specials <= cap:
                        yield qi, pair, int(j < i)


def train_rule(encoder, fit, cfg: Settings):
    """Predict whether the labelled span gains more than its neighbor in one pair."""
    pairs = list(training_pairs(fit, encoder, cfg.cap))
    tok = encoder.tokenizer
    queries = encoder.encode_texts([q.text for q in fit.queries], batch_size=cfg.query_batch)
    units = [(group_input(tok, [a.token_ids]), group_input(tok, [b.token_ids]),
              group_input(tok, [a.token_ids, b.token_ids])) for _, (a,b), _ in pairs]
    inputs = list(dict.fromkeys(unit for triple in units for unit in triple))
    vectors = dict(zip(inputs, encode_group_inputs(encoder, inputs, cfg.batch_size), strict=True))
    examples = []
    for (qi, pair, target), (a, b, together) in zip(pairs, units, strict=True):
        original = torch.cat((vectors[a], vectors[b]))
        delta = (vectors[together] - original) @ queries[qi]
        if not torch.isfinite(delta).all():
            raise ValueError("Non-finite training scores")
        label = directional_gain(float(delta[1-target]), float(delta[target])) > 1e-6
        x = features(pair[1-target].text, pair[target].text, target == 1)
        examples.append((x, int(label)))
    weights = fit_weights(examples, device=encoder.device)
    return replace(cfg.rule, weights=weights), {
        "pairs": len(examples), "positive": sum(y for _, y in examples),
        "label": "positive target directional gain > 1e-6",
        "fit_fingerprints": fit.fingerprints, "fit_coverage": fit.coverage,
    }


def layouts(encoder, dataset, cfg, rule):
    for doc in dataset.documents:
        if rule is None:
            yield from _plan(encoder, doc.chunks, cfg.cap, 8, "")
        else:
            yield from plan_dependency(encoder, doc.chunks, token_cap=cfg.cap, rule=rule)


def layout_report(groups, dataset):
    ids = [key for g in groups for key in g.chunk_ids]
    if ids != [c.chunk_id for doc in dataset.documents for c in doc.chunks]:
        raise ValueError("Native IDs or order changed")
    return {
        "chunks": len(ids), "groups": len(groups),
        "mean_context_per_chunk": sum(len(g.input.token_ids)*len(g.chunk_ids) for g in groups)/len(ids),
        "input_tokens": sum(len(tokens) for tokens in {g.input.token_ids for g in groups}),
        "partition": [list(g.chunk_ids) for g in groups],
    }


def grouped_run(encoder, dataset, queries, cfg, rule):
    start = perf_counter()
    groups = list(layouts(encoder, dataset, cfg, rule))
    vectors = torch.cat(encode_group_inputs(encoder, [g.input for g in groups], cfg.batch_size))
    seconds = perf_counter() - start
    if len(vectors) != dataset.coverage["eligible_chunks"] or not torch.isfinite(vectors).all():
        raise ValueError("Invalid group embeddings")
    rows = _metric_rows(_rank(queries, vectors, dataset, 10), dataset, 10)
    return {"per_query": rows, "build_seconds": seconds, "layout": layout_report(groups, dataset)}


def rerank_run(encoder, dataset, queries, cfg):
    index = DirectionalIndex(encoder, pair_cap=cfg.cap, batch_size=cfg.batch_size, cache_size=cfg.cache_size)
    build = index.refresh({doc.doc_id: doc.chunks for doc in dataset.documents})
    rankings, details = defaultdict(list), {}
    for q, vector in zip(dataset.queries, queries, strict=True):
        start = perf_counter()
        result = index.rank(vector, weight=cfg.weight, neighbor_weight=cfg.neighbor_weight)
        seconds = perf_counter() - start
        if result.seeds != result.rankings["naive"]:
            raise ValueError("Expansion changed the unadjusted ranking")
        for method, top in result.rankings.items():
            rankings[method].append(top)
        details[q.query_id] = {
            "candidates": result.candidates, "scores": result.scores, "pair_work": asdict(result.work),
            "shared_search_and_rescoring_seconds": seconds,
            "candidate_hit": any(q.relevance.get(key, 0) > 0 for key in result.candidates),
        }
    return {"build": asdict(build), "details": details,
            "methods": {key: _metric_rows(value, dataset, 10) for key, value in rankings.items()}}


def verify_edits(encoder, doc, query, cfg, rules):
    """Check one document against fresh snapshots. Edits are never scored with old qrels."""
    original = list(doc.chunks)
    mid = len(original) // 2
    donor = original[0]
    replaced = original.copy()
    replaced[mid] = replace(donor, chunk_id=original[mid].chunk_id)
    inserted = original[:mid] + [replace(donor, chunk_id=donor.chunk_id + "/copy")] + original[mid:]
    snapshots = [
        ("noop", original), ("replace", replaced), ("insert", inserted),
        ("delete", inserted[:mid+1] + inserted[mid+2:]), ("restore", original),
    ]
    kwargs = dict(pair_cap=cfg.cap, batch_size=cfg.batch_size, cache_size=cfg.cache_size)
    groups = {name: DependencyGroups(encoder, original, rule=rule, token_cap=cfg.cap,
                                     batch_size=cfg.batch_size)
              for name, rule in rules.items() if name.startswith("dependency")}
    index = DirectionalIndex(encoder, **kwargs)
    index.refresh({doc.doc_id: original})

    def rank(x):
        return x.rank(query, weight=cfg.weight, neighbor_weight=cfg.neighbor_weight)

    rank(index)
    events = []
    for operation, chunks in snapshots:
        stats = {"independent": index.refresh({doc.doc_id: chunks})}
        fresh = DirectionalIndex(encoder, **kwargs)
        fresh.refresh({doc.doc_id: chunks})
        torch.testing.assert_close(index.matrix, fresh.matrix, rtol=1e-5, atol=1e-6)
        left, right = rank(index), rank(fresh)
        if left.candidates != right.candidates or left.rankings != right.rankings:
            raise ValueError("Incremental and fresh candidate sets or rankings differ")
        for name, values in left.scores.items():
            torch.testing.assert_close(values, right.scores[name], rtol=1e-5, atol=1e-6)
        for name, state in groups.items():
            stats[name] = state.refresh(chunks)
            plan = plan_dependency(encoder, chunks, token_cap=cfg.cap, rule=rules[name])
            if state.group_map != tuple(g.chunk_ids for g in plan) or set(state.vectors) != set(index.ids):
                raise ValueError("Incremental partition or stable IDs differ")
            expected = torch.cat(encode_group_inputs(encoder, [g.input for g in plan], cfg.batch_size))
            actual = torch.stack([state.vectors[c.chunk_id] for c in chunks])
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        if operation == "noop" and any(s.encoder_calls or s.rewritten_vectors or s.removed_vectors
                                       for s in stats.values()):
            raise ValueError("No-op refresh invalidated vectors")
        events.append({"operation": operation, "refresh": {k: asdict(s) for k,s in stats.items()},
                       "next_query_pair_work": asdict(left.work)})
    return {"doc_id": doc.doc_id, "events": events, "status": "verified"}


def evaluate(encoder, dataset, cfg: Settings, *, fit=None, save=None, check_edits=False):
    """Run all controls on the same native evaluation corpus with one query matrix."""
    cfg.validate(encoder)
    check_split(dataset, fit)
    rules = {"content_anchored": None,
             "constant": replace(cfg.rule, p_min=.125, p_max=.125),
             "dependency_rule": cfg.rule}
    learn = None
    if fit is not None:
        rules["dependency_learned"], learn = train_rule(encoder, fit, cfg)
        if save:
            save("learner", {"rule": asdict(rules["dependency_learned"]), **learn})
    start = perf_counter()
    queries = encoder.encode_texts([q.text for q in dataset.queries], batch_size=cfg.query_batch)
    query_seconds = perf_counter() - start
    runs = rerank_run(encoder, dataset, queries, cfg)
    if save:
        save("rerank", runs)
    methods = dict(runs["methods"])
    local = StudyConfig(context_cap=cfg.cap, batch_size=cfg.batch_size, local_radius=1)
    start = perf_counter()
    vectors = encode_policy(encoder, dataset, "local_contextual", local)
    local_seconds = perf_counter()-start
    methods["local_contextual"] = _metric_rows(_rank(queries, vectors, dataset, 10), dataset, 10)
    if save:
        save("local_contextual", {"per_query": methods["local_contextual"], "build_seconds": local_seconds})
    builds = {"local_contextual": local_seconds, "naive": runs["build"]["total_seconds"]}
    for name, rule in rules.items():
        experiment = grouped_run(encoder, dataset, queries, cfg, rule)
        methods[name] = experiment["per_query"]
        builds[name] = experiment["build_seconds"]
        if save:
            save(name, {**experiment, "rule": asdict(rule) if rule else None})
    edits = None
    if check_edits:
        sources = {d.doc_id: d for d in dataset.documents if len(d.chunks) >= 3}
        qi = next((i for i,q in enumerate(dataset.queries) if q.source_doc_id in sources), None)
        if qi is None:
            raise ValueError("Edit checks require a queried source with at least three chunks")
        doc = sources[dataset.queries[qi].source_doc_id]
        edits = verify_edits(encoder, doc, queries[qi], cfg, rules)
        if save:
            save("edits", edits)
    metrics = ("ndcg@10", "recall@10")
    contrasts = [("directional", ref) for ref in
                 ("naive", "neighbor_score", "joint", "positive_gain", "local_contextual")]
    contrasts += [(m, ref) for m in rules if m.startswith("dependency")
                  for ref in ("constant", "content_anchored", "naive")]
    return {
        "status": "complete", "scope": "exploratory native train only", "config": asdict(cfg),
        "coverage": dataset.coverage, "fingerprints": dataset.fingerprints,
        "fit": learn, "shared_query_seconds": query_seconds, "build_seconds": builds,
        "edit_checks": edits["status"] if edits else "not_requested",
        "methods": {m: {s: mean(x[s] for x in rows.values()) for s in metrics}
                    for m, rows in methods.items()},
        "candidate_hit_rate": mean(r["candidate_hit"] for r in runs["details"].values()),
        "mean_candidates": mean(len(r["candidates"]) for r in runs["details"].values()),
        "paired": {f"{a}_minus_{b}": {
            s: source_paired_bootstrap(methods[a], methods[b], s, replicates=5000, seed=0) for s in metrics
        } for a, b in contrasts},
    }
