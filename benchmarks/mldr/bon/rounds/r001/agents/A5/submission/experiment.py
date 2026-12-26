"""A5 exploration on the distributed split. Never overwrite an earlier run."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
import sys

import method

SEAT = Path(__file__).resolve().parent.parent
BON = SEAT.parents[3]
sys.path.insert(0, str(BON))
from bon import check_rules, fingerprint
from evaluate import REFERENCE, measure, reference, summarize, unique_ids
from panel import digest, encode, load_part, pretty

# Margins and seed prefixes fixed before replay. The public candidate is mid.
GRID = {"tiny": (3, .01), "small": (6, .02), "tight": (10, .01),
        "mid": (10, .03), "wide": (10, .05)}
PRIMARY = "mid"


def requests(x):
    seeds, raw = x["seeds"], x["raw"]
    prefix = set(seeds)
    outsiders = [c for c in raw if c not in prefix]
    by_score = sorted(outsiders, key=raw.get, reverse=True)
    pos = {}
    for i, seed in enumerate(seeds, 1):
        for c in x["near"][seed]:
            if c not in prefix:
                pos.setdefault(c, i)
    by_seed = sorted(outsiders, key=lambda c: (pos[c], -raw[c]))
    for name, (n, margin) in GRID.items():
        yield name, method.allocate(x, margin, n), n
    # Equal target count for each query, same fusion. Swap priority only.
    n_extra = len(method.plan(x)) - 10
    yield "seed_order", seeds + by_seed[:n_extra], 10
    # Fixed number of extra requests or expanded seeds.
    yield "raw4", seeds + by_score[:4], 10
    for k in (0, 1, 2, 5):
        yield "cos" + str(k), seeds + [c for c in outsiders if pos[c] <= k], 10


def summarize_run(values):
    base = values["independent"]
    out = {}
    ours = values[PRIMARY]
    for name, items in values.items():
        report = summarize(items, base)
        for cost in ("tokens", "targets", "windows"):
            counts = sorted(m[cost] for m in items)
            report[cost + "_p95"] = counts[(95 * len(counts) - 1) // 100]
            report[cost + "_max"] = max(counts)
        diffs = [a["ndcg10"] - b["ndcg10"] for a, b in zip(ours, items, strict=True)]
        report.update(mid_delta=sum(diffs)/len(diffs), mid_wins=sum(d > 0 for d in diffs),
                      mid_losses=sum(d < 0 for d in diffs))
        out[name] = report
        print(name, *(round(report[k], 6) for k in (
            "ndcg10", "recall10", "hit1", "rescued", "lost", "targets", "windows", "tokens",
            "tokens_p95", "tokens_max", "mid_delta", "mid_wins", "mid_losses")))
    return out


def main(tag):
    if not re.fullmatch(r"[a-z0-9_-]{1,32}", tag):
        raise ValueError("Use a new short trial ID")
    check_rules(SEAT.parents[1])
    rows = load_part("explore")
    target = SEAT / "artifacts" / tag
    target.mkdir(parents=True)
    values = defaultdict(list)
    records = []
    for row in rows:
        x = row["x"]
        item = {"qid": row["qid"], "source": row["source"], "cases": {}}

        def collect(name, ranked, used):
            unique_ids(used, set(x["raw"]), "request")
            unique_ids(ranked, set(x["raw"]), "ranking")
            assert len(ranked) == 10
            m = measure(row, ranked, used)
            values[name].append(m)
            # Encode arrays as index positions within the original corpus-ordered pool.
            idx = {c: i for i, c in enumerate(x["raw"])}
            item["cases"][name] = dict(
                scores=m, ranking=[idx[c] for c in ranked], requested=[idx[c] for c in used],
                position=ranked.index(row["gold"])+1 if row["gold"] in ranked else 0)

        for name in REFERENCE:
            collect(name, *reference(name, x, row["local"]))
        for name, used, n in requests(x):
            local = {c: row["local"][c] for c in used}
            ranked = method.fuse(x, local, n)
            if name == PRIMARY:
                assert method.plan(x) == used and method.rank(x, local) == ranked
            collect(name, ranked, used)
        records.append(encode(item))
    payload = b"".join(records)
    (target/"per_query.jsonl.gz").write_bytes(gzip.compress(payload, compresslevel=3, mtime=0))
    reports = summarize_run(values)
    hist = Counter(m["targets"] for m in values[PRIMARY])
    print("targets", dict(sorted(hist.items())))
    groups = {}
    for lo, hi in [(10, 10), (11, 13), (14, 16), (17, 30)]:
        indexes = [i for i, m in enumerate(values[PRIMARY]) if lo <= m["targets"] <= hi]
        results = {"n": len(indexes)}
        for name in ("independent", "cos10", "mid", "raw4", "tiny"):
            results[name] = sum(values[name][i]["ndcg10"] for i in indexes) / len(indexes)
        groups[f"{lo}-{hi}"] = results
        print(lo, hi, results)
    print("examples zero=miss")
    parsed = [json.loads(line) for line in records]
    for ref in ("independent", "cos10"):
        for sign in (-1, 1):
            for i, item in enumerate(parsed):
                cases = item["cases"]
                if sign * (values[PRIMARY][i]["ndcg10"] - values[ref][i]["ndcg10"]) > .15:
                    print(ref, sign, i+1, {k:cases[k]["position"] for k in
                          ("independent", "cos10", "mid", "raw4", "tiny")}, values[PRIMARY][i])
                    break
    summary = dict(n=len(rows), n_sources=len({r["source"] for r in rows}),
                   grid=GRID, primary=PRIMARY, metrics=reports, groups=groups, histogram=hist,
                   submission=fingerprint(SEAT/"submission"), per_query_sha256=digest(payload),
                   index="Zero-based index in x.raw order. Position is one-based, zero if absent.",
                   stage="explore", latency_ms=None)
    (target/"metrics.json").write_bytes(pretty(summary))


if __name__ == "__main__":
    main(sys.argv[1])
