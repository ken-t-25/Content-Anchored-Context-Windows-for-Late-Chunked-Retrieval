"""Replay A6 controls and audit the official explore output. Run after bon.py trial."""
import gzip
import json
import math
import sys
from pathlib import Path

SEAT = Path(__file__).resolve().parents[1]
OUT = SEAT / "artifacts"
sys.path.insert(0, str(SEAT.parents[3]))
from bon import check_rules, fingerprint
from evaluate import interval, measure, unique_ids
from panel import digest, encode, load_part, pretty, require, write_once

NAMES = ("independent", "final", "always_open", "always_closed", "r002_a5",
         "closed_seeds", "no_bonus")
COSTS = ("targets", "windows", "tokens", "extra_raw")
KEYS = ("ndcg10", "recall10", "hit1", "tokens")


def source(c):
    return c.rpartition("_")[0]


def routes(x):
    """Construct K, M and B from public definitions, independently of method.py."""
    seeds, raw = x["seeds"], x["raw"]
    near = x["near"]
    require(set(raw) == {c for s in seeds for c in near[s]} and
            all(source(c) == source(s) for s in seeds for c in near[s]), "Illegal pool")
    t = raw[seeds[9]]
    g = {d: max(0, max(raw[s] for s in seeds if source(s) == d) - t)
         for d in map(source, seeds)}
    extra = sorted((c for c in raw if c not in seeds), key=lambda c: -raw[c] - g[source(c)])
    k = seeds + extra[:4]
    m = [c for c in raw if c in seeds or raw[c] >= t - 0.03]
    active = raw[seeds[0]] - raw[seeds[1]] <= 0.025
    for name in NAMES:
        on = name == "always_open" or (active and name not in ("independent", "always_closed"))
        keep = name == "independent" or (not on and name == "closed_seeds")
        pool = seeds if keep else k if on and name != "r002_a5" else m
        yield name, pool, pool if on else [], g, keep


def rerank(x, pool, local, g, keep, bonus):
    if keep:
        return list(x["seeds"])
    raw = x["raw"]

    def score(c):
        base = 2 * raw[c] + local[c] if local else 3 * raw[c]
        return base + (3 * g[source(c)] if bonus else 0)

    return sorted((c for c in raw if c in pool), key=score, reverse=True)[:10]


def score_all(row, official):
    x = row["x"]
    legal = set(x["raw"])
    items = {}
    for name, pool, req, g, keep in routes(x):
        unique_ids(req, legal, "requests")
        ranking = rerank(x, pool, {c: row["local"][c] for c in req}, g, keep, name != "no_bonus")
        unique_ids(ranking, set(pool), "ranking")
        require(len(ranking) == 10, "Truncated ranking")
        m = measure(row, ranking, req)
        item = dict(qid=row["qid"], source=row["source"], ranking=ranking, requested=req, candidate=m)
        if name == "final":
            require(all(v == official[k] for k, v in item.items()), "Official output mismatch")
        docs = set(map(source, ranking))
        m.update(dochit=int(row["source"] in docs), docs=len(docs),
                 extra_raw=0 if keep else len(legal)-10)
        items[name] = item
    if not items["final"]["requested"]:
        require(items["r002_a5"] == items["final"] == items["always_closed"] and
                all(items["final"]["candidate"][k] == 0 for k in COSTS[:3]), "Closed path")
    else:
        require(items["final"] == items["always_open"] == items["closed_seeds"], "Open path")
    return items


def summary(ms):
    result = {k: sum(m[k] for m in ms)/len(ms) for k in ms[0]}
    result["p95"] = {k: sorted(m[k] for m in ms)[math.ceil(0.95*len(ms))-1] for k in COSTS}
    return result


def paired(ms, ref):
    pairs = list(zip(ms, ref, strict=True))
    out = {"delta": {k: sum(a[k]-b[k] for a, b in pairs)/len(pairs) for k in ms[0]}}
    for k in ("ndcg10", "recall10", "hit1", "dochit"):
        out[k] = {"up": sum(a[k] > b[k] for a, b in pairs),
                  "down": sum(a[k] < b[k] for a, b in pairs)}
    return out


def mix(p, a, b):
    return {k: a[k] if a[k] == b[k] else p*a[k] + (1-p)*b[k] for k in a}


def mixture_p95(p, opened):
    # All closed-route local costs are zero. Both routes evaluate the same D pool.
    n = len(opened)
    rank = max(0, math.ceil(n*(p-0.05)/p))
    return {k: (sorted(m[k] for m in opened)[rank-1] if rank else 0) for k in COSTS[:3]}


def main():
    check_rules(SEAT.parents[1])
    rows = load_part("explore")
    report = json.loads((OUT/"final/metrics.json").read_bytes())
    raw = gzip.decompress((OUT/"final/per_query.jsonl.gz").read_bytes())
    require(digest(raw) == report["per_query_sha256"] and report["stage"] == "explore" and
            report["submission"] == fingerprint(SEAT/"submission"), "Check official replay")
    official = map(json.loads, raw.splitlines())
    result = [score_all(r, o) for r, o in zip(rows, official, strict=True)]
    metrics = {name: [q[name]["candidate"] for q in result] for name in NAMES}
    final, base = metrics["final"], metrics["independent"]
    sources = [r["source"] for r in rows]
    ledger, review = [], {}

    def save(name, ms, details, stats, against_base, **extra):
        stats.update(rescued=against_base["recall10"]["up"], lost=against_base["recall10"]["down"])
        review[name] = dict(metrics=stats, vs_independent=against_base, **extra)
        if name == "independent":
            return
        if name == "final":
            require(all(stats[k] == v for k, v in report["metrics"]["candidate"].items()),
                    "Summary mismatch")
        else:
            payload = b"".join(map(encode, details))
            control = dict(name=name, stage="explore", split=report["split"], n_queries=len(ms),
                           n_sources=len(set(sources)), submission=report["submission"],
                           metrics={"candidate": stats}, per_query_sha256=digest(payload), **extra)
            write_once(OUT/name/"per_query.jsonl.gz", gzip.compress(payload, mtime=0))
            write_once(OUT/name/"metrics.json", pretty(control))
        ledger.append(dict(name=name, kind="primary" if name == "final" else "control",
                           evidence=f"artifacts/{name}/metrics.json", **{k: stats[k] for k in KEYS}))

    for name, ms in metrics.items():
        save(name, ms, (q[name] for q in result), summary(ms), paired(ms, base))
    opened, closed = metrics["always_open"], metrics["always_closed"]
    for field, name in [("tokens", "random_tokens"), ("active", "random_rate")]:
        p = sum(m[field] for m in final) / sum(m[field] for m in opened)
        require(0 < p < 1, "Degenerate gate")
        ms = [mix(p, a, b) for a, b in zip(opened, closed, strict=True)]
        metrics[name] = ms
        weights = {"always_open": p, "always_closed": 1-p}
        details = (dict(qid=r["qid"], source=r["source"], weights=weights, candidate=m)
                   for r, m in zip(rows, ms, strict=True))
        stats = summary(ms)
        stats["p95"].update(mixture_p95(p, opened))
        require(math.isclose(stats[field], review["final"]["metrics"][field]), "Budget mismatch")
        rel = {k: mix(p, v, review["always_closed"]["vs_independent"][k])
               for k, v in review["always_open"]["vs_independent"].items()}
        save(name, ms, details, stats, rel, weights=weights)

    for name, ms in metrics.items():
        if name == "final":
            continue
        comp = paired(final, ms)
        if name in ("always_open", "r002_a5", "random_tokens", "random_rate"):
            diffs = [a["ndcg10"]-b["ndcg10"] for a, b in zip(final, ms, strict=True)]
            comp["ci95_ndcg10"] = interval(diffs, sources)
        review[name]["final_vs_query_mean"] = comp
    groups = {}
    for active in (True, False):
        for correct in (None, True, False):
            ids = [i for i, r in enumerate(rows) if bool(final[i]["active"]) == active and
                   (correct is None or (source(r["x"]["seeds"][0]) == r["source"]) == correct)]
            subset = {k: [ms[i] for i in ids] for k, ms in metrics.items() if k in NAMES}
            label = ("open" if active else "closed") + {None: "", True: "_right", False: "_wrong"}[correct]
            groups[label] = dict(n=len(ids), metrics={k: summary(v) for k, v in subset.items()},
                                 final_vs={k: paired(subset["final"], v) for k, v in subset.items()})
    write_once(OUT/"diagnostics.json", pretty(dict(overview=review, by_gate=groups)))
    write_once(OUT/"ledger.json", pretty(ledger))
    print(json.dumps(ledger, indent=2))


if __name__ == "__main__":
    main()
