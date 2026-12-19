"""Explore only. Enumerate the designs in artifacts/design.md and retain every query."""
import gzip
import math
from pathlib import Path
import sys

import method as m

ROLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROLE.parents[3]))
import bon
import evaluate
from panel import digest, encode, load_part, pretty, write_once

CONTROLS = {"zero": 0.0, "half": 0.5, "full": 1.0}
VARIANTS = ("doc-up", "chunk-up", "doc-down", "chunk-down", "doc-floor", "pair", "cap", "lead")
SCALE = 0.025


def settings(x):
    raw, seeds = x["raw"], x["seeds"]
    g = m.support(x)
    c = raw[seeds[0]] - raw[seeds[1]]
    scores = sorted(g.values(), reverse=True)
    gap = scores[0] - scores[1] if len(scores) > 1 else None
    bonuses = {key: {d: 3 * v * w for d, v in g.items()} for key, w in CONTROLS.items()}
    if gap is None:
        bonuses.update({key: dict.fromkeys(g, 0.0) for key in VARIANTS})
    else:
        u, z = gap / (gap + SCALE), c / (c + SCALE)
        weights = (u, z, 1 - u, 1 - z, (1 + u) / 2)
        for name, w in zip(VARIANTS[:5], weights, strict=True):
            bonuses[name] = {d: 3 * v * w for d, v in g.items()}
        b = scores[1]
        bonuses["pair"] = {d: 3 * min(v, b) for d, v in g.items()}
        bonuses["cap"] = {d: 3 * (min(v, b) + max(v - b, 0) * (1 - u)) for d, v in g.items()}
        bonuses["lead"] = {d: 3 * max(v - b, 0.0) for d, v in g.items()}
    return bonuses, gap, c


def stats(row, top, used):
    docs = {m.doc(c) for c in top}
    return dict(evaluate.measure(row, top, used),
                doc_hit=int(row["source"] in docs), docs=len(docs))


def screen(root):
    bon.check_rules(ROLE.parents[1])
    rows = load_part("explore")
    assert len(rows) == len({r["source"] for r in rows}) == 4396
    names = [*CONTROLS, *VARIANTS]
    records = {name: bytearray() for name in names}
    metrics = {name: [] for name in names}
    baseline = []
    for row in rows:
        x = row["x"]
        seeds = x["seeds"]
        assert m.doc(row["gold"]) == row["source"]
        assert len(seeds) == len(set(seeds)) == 10
        assert all(m.doc(s) == m.doc(c) for s in seeds for c in x["near"][s])
        used = m.plan(x)
        assert len(used) == len(set(used)) == min(14, len(x["raw"]))
        local = {c: row["local"][c] for c in used}
        bonuses, gap, c = settings(x)
        baseline.append(stats(row, seeds, []))
        for name, bonus in bonuses.items():
            top = m.rerank(x, local, bonus)
            assert len(set(top)) == len(top) == 10 and set(top) <= set(used)
            result = stats(row, top, used)
            metrics[name].append(result)
            records[name].extend(encode(dict(qid=row["qid"], source=row["source"],
                gap=gap, chunk_gap=c, ranking=top, requested=used, candidate=result)))
    for name in names:
        series = metrics[name]
        scores = evaluate.summarize(series, baseline)
        p95 = {k: sorted(v[k] for v in series)[math.ceil(len(rows) * .95) - 1]
               for k in ("targets", "windows", "tokens", "docs")}
        payload = bytes(records[name])
        report = dict(stage="explore", n_queries=len(rows), name=name,
                      metrics=scores, p95=p95, per_query_sha256=digest(payload))
        write_once(root/name/"per_query.jsonl.gz", gzip.compress(payload, mtime=0))
        write_once(root/name/"metrics.json", pretty(report))
        print(name, *(round(scores[k], 7) for k in (*evaluate.METRICS, "doc_hit", "docs")),
              scores["rescued"], scores["lost"], flush=True)


if __name__ == "__main__":
    screen(ROLE/"artifacts")
