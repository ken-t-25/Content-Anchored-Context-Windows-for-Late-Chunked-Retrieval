"""A3 offline diagnostics. Use the assigned explore panel only."""
import gzip
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROLE = Path(__file__).resolve().parents[1]
OUT = ROLE / "artifacts"
sys.path.insert(0, str(ROLE.parents[3]))
from bon import check_rules
from evaluate import measure, summarize
from panel import LOCK, digest, encode, load_part, pretty, require, write_once

CONTROLS = ("zero", "half", "full")
RULES = ("spread", "dense", "discount", "support", "repeat", "adjacent", "separate", "repeat_only")
NAMES = CONTROLS + RULES
COSTS = ("targets", "windows", "tokens")


def doc(c):
    return c.rsplit("_", 1)[0]


def settings(x):
    """Only seed counts and the visible one-hop pool enter these calculations."""
    raw, seeds = x["raw"], x["seeds"]
    ids = set(seeds)
    require(len(ids) == len(seeds) == 10, "invalid seed list")
    require(set(raw) == {v for s in seeds for v in x["near"][s]}, "pool mismatch")
    counts = Counter(map(doc, seeds))
    pairs = Counter()
    for s in seeds:
        for v in set(x["near"][s]):
            require(doc(v) == doc(s), "foreign neighbor")
            if v in ids and v != s:
                require(s in x["near"][v], "asymmetric pair")
                if s < v:
                    pairs[doc(s)] += 1
    gaps = {d: max(0., max(raw[s] for s in seeds if doc(s) == d) - raw[seeds[-1]])
            for d in counts}
    extra = sorted((c for c in raw if c not in ids),
                   key=lambda c: raw[c] + gaps[doc(c)], reverse=True)
    requested = list(seeds) + extra[:4]
    m, peak = len(counts), 3 * max(gaps.values())
    all_bonus = {name: {} for name in NAMES}
    for d, n in counts.items():
        e, b = pairs[d], 3 * gaps[d]
        require(0 <= e < n, "nonlinear adjacency")
        inc = peak * (1 - 1/n) / 4
        amounts = (0., b/2, b, b*(m-1)/9, b*(10-m)/9, b/n, b*(1-1/(2*n)),
                   b/2 + inc, b/2 + peak*(1-1/(1+e))/4, b/2 + peak*(1-1/(n-e))/4, inc)
        for name, amount in zip(NAMES, amounts, strict=True):
            all_bonus[name][d] = amount
    return requested, all_bonus


def diagnostics(row, ranked, requested):
    docs = set(map(doc, ranked))
    return dict(**measure(row, ranked, requested),
                dochit=int(row["source"] in docs), documents=len(docs))


def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


def sweep(verify):
    check_rules(ROLE.parents[1])
    rows = load_part("explore")
    require(len(rows) == 4396 and len({r["source"] for r in rows}) == 4396, "bad panel")
    baseline, stats = [], {name: [] for name in NAMES}
    records = {name: bytearray() for name in NAMES}
    for row in rows:
        x = row["x"]
        requested, bonuses = settings(x)
        scores = {c: 2*v + row["local"][c] for c, v in x["raw"].items() if c in requested}
        baseline.append(diagnostics(row, x["seeds"], []))
        require(doc(row["gold"]) == row["source"], "identity mismatch")
        for name, bonus in bonuses.items():
            ranked = sorted(scores, key=lambda c: scores[c]+bonus[doc(c)], reverse=True)[:10]
            result = diagnostics(row, ranked, requested)
            stats[name].append(result)
            records[name].extend(encode(dict(qid=row["qid"], source=row["source"],
                                             ranking=ranked, requested=requested, candidate=result)))
    print("rule ndcg10 recall10 hit1 dochit documents rescued lost")
    for name, metrics in stats.items():
        payload = bytes(records[name])
        summary = summarize(metrics, baseline)
        report = dict(name=name, stage="explore", n_queries=len(rows), n_sources=len(rows),
                      split=digest(LOCK.read_bytes()), metrics={"candidate": summary},
                      p95={k: p95([v[k] for v in metrics]) for k in COSTS},
                      latency_ms=None, per_query_sha256=digest(payload))
        print(name, *(round(summary[k], 7) for k in
                      ("ndcg10","recall10","hit1","dochit","documents","rescued","lost")))
        target = OUT / name
        if verify:
            require(gzip.decompress((target/"per_query.jsonl.gz").read_bytes()) == payload
                    and json.loads((target/"metrics.json").read_bytes()) == report, name)
        else:
            write_once(target/"per_query.jsonl.gz", gzip.compress(payload, compresslevel=3, mtime=0))
            write_once(target/"metrics.json", pretty(report))


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["--verify"]), "usage: sweep.py [--verify]")
    sweep("--verify" in sys.argv)
