"""Offline A6 diagnostics. Run from project root. No training at inference time."""
import gzip
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEAT = HERE.parent
BON = SEAT.parents[3]
sys.path.insert(0, str(BON))
from bon import check_rules
from evaluate import REFERENCE, measure, reference, summarize
from panel import LOCK, digest, encode, load_part, pretty, write_once

# Signed thousandths of mean cosine per doubling of window size.
GRID = (-40, -20, -10, -5, 5, 10, 20, 40)
NAMES = [f"length_{k}" for k in GRID]


def fold(row):
    return int(hashlib.sha256(("r001/A6/0/" + row["source"]).encode()).hexdigest(), 16) % 5


def position(row, ranking):
    return ranking.index(row["gold"]) + 1 if row["gold"] in ranking else 0


def variants(row):
    x, local = row["x"], row["local"]
    base = {name: reference(name, x, local) for name in REFERENCE}
    yield from base.items()
    used = base["cos3"][1]
    prior = [math.log2(x["tokens"][c] / 512) for c in used]
    offset = len(used) // 2
    shifted = prior[offset:] + prior[:offset]
    fused = [(2 * x["raw"][c] + local[c]) / 3 for c in used]
    for k, name in zip(GRID, NAMES, strict=True):
        for tag, vals in ((name, prior), ("rotate_" + str(k), shifted)):
            scores = {c: s + (k / 1000) * z for c, s, z in zip(used, fused, vals, strict=True)}
            yield tag, (sorted(used, key=scores.get, reverse=True)[:10], used)


def contrast(a, b):
    d = [u["ndcg10"] - v["ndcg10"] for u, v in zip(a, b, strict=True)]
    return dict(n=len(d), delta=sum(d) / len(d), wins=sum(t > 0 for t in d),
                losses=sum(t < 0 for t in d),
                rescued=sum(u["recall10"] > v["recall10"] for u, v in zip(a, b)),
                lost=sum(u["recall10"] < v["recall10"] for u, v in zip(a, b)))


def analyze(tag):
    assert re.fullmatch(r"[a-z0-9_-]+", tag)
    target = SEAT / "artifacts" / tag
    if target.exists():
        raise FileExistsError(target)
    check_rules(SEAT.parents[1])
    rows = load_part("explore")
    ids = [fold(row) for row in rows]
    detail, stats = [], {}
    for row, ix in zip(rows, ids, strict=True):
        record = dict(qid=row["qid"], source=row["source"], fold=ix, ranks={})
        for name, (ranking, used) in variants(row):
            stats.setdefault(name, []).append(measure(row, ranking, used))
            record["ranks"][name] = position(row, ranking)
        detail.append(record)

    def subset(name, keep):
        return [m for m, i in zip(stats[name], ids) if keep(i)]

    def choose(keep):
        # Tie break in favor of smaller |slope|. Zero is part of the grid.
        def objective(name):
            return sum(m["ndcg10"] for m in subset(name, keep))
        return max(["cos3", *sorted(NAMES, key=lambda n: abs(int(n.split("_")[1])))], key=objective)

    choices = [choose(lambda i: i != f) for f in range(5)]
    selected = choose(lambda i: True)
    stats["oof"] = [stats[choices[i]][j] for j, i in enumerate(ids)]
    report = dict(stage="explore", split=digest(LOCK.read_bytes()), n=len(rows),
                  sources=len(set(r["source"] for r in rows)), folds=choices, selected=selected,
                  primary="length_10", grid=GRID, metrics={}, paired={}, by_fold={})
    for name, values in stats.items():
        metrics = summarize(values, stats["independent"])
        paired = contrast(values, stats["cos3"])
        report["metrics"][name] = metrics
        report["paired"][name] = paired
        print(name, round(metrics["ndcg10"], 7), round(metrics["recall10"], 6),
              round(metrics["hit1"], 6), paired)

    for name in [selected, "oof", "length_10"]:
        report["by_fold"][name] = [
            contrast(subset(name, lambda i: i == f), subset("cos3", lambda i: i == f))
            for f in range(5)]
    hist = Counter()
    example = {}
    for row, d in zip(rows, detail):
        a, b = d["ranks"][selected], d["ranks"]["cos3"]
        if a == b:
            continue
        mode = ("rescue" if b == 0 else "lost" if a == 0 else "new_first" if a == 1
                else "lost_first" if b == 1 else "up" if a < b else "down")
        hist[mode] += 1
        n = row["x"]["tokens"][row["gold"]]
        example.setdefault(mode, dict(qid=row["qid"], from_rank=b, to_rank=a, tokens=n))
    report.update(changes=dict(hist), examples=example)
    payload = b"".join(encode(d) for d in detail)
    report["per_query_sha256"] = digest(payload)
    write_once(target / "per_query.jsonl.gz", gzip.compress(payload, mtime=0))
    write_once(target / "metrics.json", pretty(report))
    print("Selection", selected, choices, report["by_fold"], dict(hist), example)


if __name__ == "__main__":
    analyze(sys.argv[1])
