"""Shared, model-free reranking and exact chunk metrics for a Best-of-N round."""
import copy
import gzip
import importlib.util
import json
import math
import sys
from collections import defaultdict

import numpy as np

from panel import ROOT, LOCK, digest, encode, load_part, pretty, require, write_once

sys.path.insert(0, str(ROOT))
from latechunk.retrieval import ndcg_at_k, recall_at_k

REFERENCE = ("independent", "rrf3", "cos3", "cos10")
METRICS = ("ndcg10", "recall10", "hit1")


def subset(x, k):
    return {c for seed in x["seeds"][:k] for c in x["near"][seed]}


def reference(name, x, local):
    seeds = x["seeds"]
    raw = x["raw"]
    if name == "independent":
        return seeds, []
    region = subset(x, 3)
    if name == "rrf3":
        used = [c for c in raw if c in region]
        ctx = sorted(used, key=local.get, reverse=True)[:10]
        a = {c: i for i, c in enumerate(seeds, 1)}
        b = {c: i for i, c in enumerate(ctx, 1)}
        scale = math.lcm(*range(2, 12))

        def key(c):
            score = (2*scale//(1+a[c]) if c in a else 0) + (scale//(1+b[c]) if c in b else 0)
            return -score, a.get(c, 12), b.get(c, 12)
        return sorted(a.keys() | b.keys(), key=key)[:10], used
    require(name in {"cos3", "cos10"}, "Unknown reference")
    used = [c for c in raw if name == "cos10" or c in region or c in seeds]
    return sorted(used, key=lambda c: 2*raw[c]+local[c], reverse=True)[:10], used


def unique_ids(keys, legal, label):
    require(isinstance(keys, (tuple, list)) and all(isinstance(k, str) for k in keys),
            f"{label} must be a list of chunk IDs")
    require(len(keys) == len(set(keys)) and set(keys) <= legal, f"Duplicate or illegal {label}")


def predict(method, row):
    # No qid, source of the positive, label or unrequested local scores enter the callbacks.
    x = row["x"]
    legal = set(x["raw"])
    requested = method.plan(copy.deepcopy(x))
    unique_ids(requested, legal, "context request")
    requested = tuple(requested)
    ranked = method.rank(copy.deepcopy(x), {c:row["local"][c] for c in requested})
    unique_ids(ranked, legal, "ranking")
    require(len(ranked) == 10, "Expected exactly ten chunks per query")
    return list(ranked), requested


def measure(row, ranked, requested):
    gold = row["gold"]
    rel = {gold: 1}
    windows = {row["signatures"][c]: row["x"]["tokens"][c] for c in requested}
    return dict(ndcg10=ndcg_at_k(ranked, rel, 10), recall10=recall_at_k(ranked, rel, 10),
                hit1=int(ranked[0] == gold), targets=len(requested), windows=len(windows),
                tokens=sum(windows.values()), active=int(bool(requested)))


def interval(deltas, sources, reps=10000):
    """Paired cluster bootstrap, retaining the query-weighted mean when clusters vary in size."""
    require(len(sources) == len(deltas) and len(set(sources)) > 1, "Not enough clusters")
    groups = defaultdict(list)
    for source, diff in zip(sources, deltas, strict=True):
        groups[source].append(diff)
    totals = np.array([sum(v) for v in groups.values()], dtype=float)
    sizes = np.array([len(v) for v in groups.values()])
    rng = np.random.default_rng(0)
    draws = []
    for start in range(0, reps, 100):
        ix = rng.integers(0, len(sizes), size=(min(100, reps-start), len(sizes)))
        draws.extend(totals[ix].sum(axis=1)/sizes[ix].sum(axis=1))
    return np.quantile(draws, [.025, .975]).tolist()


def load_method(folder):
    path = folder/"method.py"
    spec = importlib.util.spec_from_file_location("candidate_method", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(callable(module.plan) and callable(module.rank), "Implement plan and rank")
    return module


def summarize(metrics, baseline):
    mean = {k: sum(r[k] for r in metrics)/len(metrics) for k in metrics[0]}
    mean["rescued"] = sum(r["recall10"] > b["recall10"] for r,b in zip(metrics,baseline,strict=True))
    mean["lost"] = sum(r["recall10"] < b["recall10"] for r,b in zip(metrics,baseline,strict=True))
    return mean


def evaluate(stage, target, submission=None, identity=None):
    rows = load_part(stage)
    method = load_method(submission) if submission else None
    stats = defaultdict(list)
    detail = []
    for row in rows:
        out = dict(qid=row["qid"], source=row["source"])
        for name in REFERENCE:
            ranked, used = reference(name, row["x"], row["local"])
            m = measure(row, ranked, used)
            stats[name].append(m)
            out[name] = m["ndcg10"]
        if method:
            ranked, used = predict(method, row)
            m = measure(row, ranked, used)
            stats["candidate"].append(m)
            out.update(ranking=ranked, requested=list(used), candidate=m)
        detail.append(out)
    results = {name:summarize(v, stats["independent"]) for name,v in stats.items()}
    report = dict(stage=stage, n_queries=len(rows), n_sources=len({r["source"] for r in rows}),
                  split=digest(LOCK.read_bytes()), submission=identity, metrics=results,
                  latency_ms=None, timing="Offline replay. No GPU or end-to-end latency measurement.")
    if method:
        comparisons = {}
        for name in REFERENCE:
            diff = [a["ndcg10"]-b["ndcg10"] for a,b in zip(stats["candidate"], stats[name], strict=True)]
            comparisons[name] = dict(delta=sum(diff)/len(diff), improved=sum(d>0 for d in diff),
                                     worsened=sum(d<0 for d in diff))
            if stage != "explore":
                comparisons[name]["ci95"] = interval(diff, [r["source"] for r in rows])
        report["paired_ndcg10"] = comparisons
        if stage != "explore":
            report["bootstrap"] = dict(reps=10000, seed=0, unit="source_doc_id")
    payload = b"".join(encode(r) for r in detail)
    report["per_query_sha256"] = digest(payload)
    write_once(target/"per_query.jsonl.gz", gzip.compress(payload, mtime=0))
    write_once(target/"metrics.json", pretty(report))
    return report
