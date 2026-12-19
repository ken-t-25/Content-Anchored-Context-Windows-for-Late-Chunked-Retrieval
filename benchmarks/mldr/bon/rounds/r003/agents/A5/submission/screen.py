"""Offline explore-only replay. Run after the official final trial to produce ledger.json."""
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import method

HOME = Path(__file__).resolve().parents[1]
OUT = HOME / "artifacts"
sys.path.insert(0, str(HOME.parents[3]))
from bon import check_rules
from evaluate import measure, summarize
from panel import digest, encode, load_part, pretty, require, write_once

# (scale on B, directional offset in F units, boundary rule)
CONFIG = {
    "zero": (0, 0, "none"), "half": (.5, 0, "none"), "full": (1, 0, "none"),
    "head03": (.5, .03, "head"), "head06": (.5, .06, "head"), "head12": (.5, .12, "head"),
    "full06": (1, .06, "head"), "only06": (0, .06, "head"),
    "edge06": (.5, .06, "edge"), "tail06": (.5, .06, "tail"), "any06": (.5, .06, "any"),
}
CONTROLS = ("zero", "half", "full")


def bonuses(x, scale, amount, rule):
    near = x["near"]
    top = method.leaders(x)
    head = {d for d, c in top.items() if near[c][0] == c}
    tail = {d for d, c in top.items() if near[c][-1] == c}
    any_lead = {method.doc(c) for c in x["seeds"] if near[c][0] == c}
    marked = {"head": head, "tail": tail, "edge": head | tail, "any": any_lead, "none": set()}[rule]
    return {d: scale * (3 * g) + amount * (d in marked) for d, g in method.gains(x).items()}


def score(row, ranking, requested):
    docs = {method.doc(c) for c in ranking}
    return dict(measure(row, ranking, requested), doc_hit=int(row["source"] in docs), docs=len(docs))


def replay(rows, name, config, base):
    stats, payload = [], bytearray()
    for row in rows:
        x = row["x"]
        requested = method.plan(x)
        local = {c: row["local"][c] for c in requested}
        ranked = method.ordered(x, local, bonuses(x, *config))
        require(len(ranked) == len(set(ranked)) == 10 and set(ranked) <= local.keys(), "Bad rank")
        m = score(row, ranked, requested)
        stats.append(m)
        payload.extend(encode(dict(qid=row["qid"], source=row["source"], ranking=ranked,
                                   requested=requested, candidate=m)))
    avg = summarize(stats, base)
    p95 = {k: sorted(m[k] for m in stats)[math.ceil(.95 * len(stats)) - 1]
           for k in ("targets", "windows", "tokens")}
    report = dict(name=name, config=config, stage="explore", n_queries=len(rows),
                  n_sources=len({r["source"] for r in rows}), metrics=avg,
                  p95=p95, per_query_sha256=digest(payload))
    write_once(OUT / name / "per_query.jsonl.gz", gzip.compress(bytes(payload), mtime=0))
    write_once(OUT / name / "metrics.json", pretty(report))
    print(name, *(round(avg[k], 6) for k in ("ndcg10", "recall10", "hit1", "doc_hit", "docs")),
          avg["rescued"], avg["lost"])
    return stats


def profile(rows):
    # Offline description of the first two distinct sources, never used at prediction.
    counts = defaultdict(Counter)
    for row in rows:
        x = row["x"]
        top = method.leaders(x)
        if len(top) < 2:
            continue
        for i, (d, c) in enumerate(list(top.items())[:2], 1):
            near = x["near"][c]
            side = "middle" if len(near) == 3 else "start" if near[0] == c else "end"
            size = 50 * int(x["tokens"][c] / len(near) / 50)
            for key in ("all", side, size):
                counts[f"{i}_{key}"].update(n=1, correct=int(d == row["source"]), hit=int(c == row["gold"]))
    return counts


def compare(left, right):
    diff = [x["ndcg10"] - y["ndcg10"] for x, y in zip(left, right, strict=True)]
    return dict(n=len(diff), delta=sum(diff) / len(diff), wins=sum(d > 0 for d in diff),
                losses=sum(d < 0 for d in diff),
                changes={k: [sum(x[k] > y[k] for x, y in zip(left, right, strict=True)),
                             sum(x[k] < y[k] for x, y in zip(left, right, strict=True))]
                         for k in ("recall10", "hit1", "doc_hit")})


def finalize(rows, stats, selected):
    report = json.loads((OUT / "final/metrics.json").read_bytes())
    payload = gzip.decompress((OUT / "final/per_query.jsonl.gz").read_bytes())
    require(report["per_query_sha256"] == digest(payload), "Official checksum")
    screen = gzip.decompress((OUT / selected / "per_query.jsonl.gz").read_bytes())
    for a, b in zip(map(json.loads, payload.splitlines()), map(json.loads, screen.splitlines()), strict=True):
        require(all(a[k] == b[k] for k in ("qid", "source", "ranking", "requested")), "Replay mismatch")
    primary = stats[selected]
    summaries = {name: compare(primary, ref) for name, ref in stats.items() if name != selected}
    for key in (True, False):
        ix = [i for i, r in enumerate(rows) if (method.doc(r["x"]["seeds"][0]) == r["source"]) == key]
        for name in CONTROLS:
            summaries[f"vs_{name}_raw_top_doc_{key}"] = compare(
                [primary[i] for i in ix], [stats[name][i] for i in ix])
    write_once(OUT / "paired.json", pretty(summaries))
    ledger = []
    for name, metrics in stats.items():
        tag = "final" if name == selected else name
        kind = "primary" if name == selected else "control" if name in CONTROLS else "variant"
        avg = {k: sum(m[k] for m in metrics) / len(rows) for k in ("ndcg10", "recall10", "hit1", "tokens")}
        if name == selected:
            require(all(report["metrics"]["candidate"][k] == v for k, v in avg.items()), "Metric mismatch")
        ledger.append(dict(name=tag, kind=kind, **avg, evidence=f"artifacts/{tag}/metrics.json"))
    write_once(OUT / "ledger.json", pretty(ledger))


if __name__ == "__main__":
    check_rules(HOME.parents[1])
    data = load_part("explore")
    require(len(data) == 4396 and all(method.doc(r["gold"]) == r["source"] for r in data), "Wrong cohort")
    write_once(OUT / "profile.json", pretty(profile(data)))
    independent = [score(r, r["x"]["seeds"], []) for r in data]
    print("independent", summarize(independent, independent))
    records = {name: replay(data, name, cfg, independent) for name, cfg in CONFIG.items()}
    if len(sys.argv) > 1:
        finalize(data, records, sys.argv[1])
