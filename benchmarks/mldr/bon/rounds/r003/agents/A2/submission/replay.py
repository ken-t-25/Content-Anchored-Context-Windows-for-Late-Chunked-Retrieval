"""Offline explore sweep, then pair the frozen official trial to this sweep."""

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import method as m

ROLE = Path(__file__).resolve().parents[1]
OUTPUT = ROLE / "artifacts"
sys.path.insert(0, str(ROLE.parents[3]))
import bon
from evaluate import interval, measure, summarize
from panel import digest, encode, load_part, pretty, require, write_once

CONTROLS = ("zero", "half", "full")
VARIANTS = ("exact_gate", "doc_gate", "half_gate", "min_support",
            "cross_blend", "blend_seed", "blend", "shared")
METRICS = ("ndcg10", "recall10", "hit1", "tokens")


def record(row, requested, ranked, state):
    require(len(set(ranked)) == len(ranked) == 10 and set(ranked) <= set(requested),
            "Invalid top ten")
    docs = {m.doc(c) for c in ranked}
    stats = measure(row, ranked, requested)
    stats.update(doc_hit=int(row["source"] in docs), distinct=len(docs),
                 top_doc_hit=int(m.doc(ranked[0]) == row["source"]))
    return dict(qid=row["qid"], source=row["source"], state=state,
                raw_doc_hit1=m.doc(row["x"]["seeds"][0]) == row["source"],
                requested=requested, ranking=ranked, candidate=stats)


def paired(data, base, with_ci=False):
    pairs = list(zip(data, base, strict=True))
    a, b = [r["candidate"] for r in data], [r["candidate"] for r in base]
    ndcg = [u["ndcg10"] - v["ndcg10"] for u, v in zip(a, b, strict=True)]
    result = dict(n=len(data), delta_ndcg10=sum(ndcg)/len(ndcg),
                  improved=sum(d > 0 for d in ndcg), worsened=sum(d < 0 for d in ndcg),
                  top_changed=sum(r["ranking"][0] != s["ranking"][0] for r, s in pairs),
                  top_doc_changed=sum(m.doc(r["ranking"][0]) != m.doc(s["ranking"][0])
                                      for r, s in pairs),
                  delta_distinct=sum(u["distinct"] - v["distinct"]
                                     for u, v in zip(a, b, strict=True))/len(data))
    for key in ("recall10", "hit1", "doc_hit", "top_doc_hit"):
        result[key] = dict(gain=sum(u[key] > v[key] for u, v in zip(a, b, strict=True)),
                           loss=sum(u[key] < v[key] for u, v in zip(a, b, strict=True)))
    if with_ci:
        result["ci95_ndcg10"] = interval(ndcg, [r["source"] for r in data])
    return result


def comparison(data, base):
    groups = {}
    for field, keys in (("state", ("same", "within", "across")), ("raw_doc_hit1", (True, False))):
        for key in keys:
            a, b = ([r for r in src if r[field] == key] for src in (data, base))
            groups[f"{field}={key}"] = paired(a, b)
    return dict(overall=paired(data, base), groups=groups)


def sweep():
    rows = load_part("explore")
    samples = {name: [] for name in CONTROLS + VARIANTS}
    seed_stats = []
    for row in rows:
        x = row["x"]
        requested = m.plan(x)
        require(len(set(requested)) == len(requested) and len(requested) <= 14, "Invalid K")
        require(m.doc(row["gold"]) == row["source"], "Source identity mismatch")
        seed_stats.append(measure(row, x["seeds"], []))
        local = {c: row["local"][c] for c in requested}
        state = m.conflict(x, local)
        for name, data in samples.items():
            add = m.bonus(x, local, name)
            require(set(add) == {m.doc(c) for c in requested}
                    and all(math.isfinite(v) for v in add.values()), "Invalid bonus")
            ranked = m.ranked(x, local, add)
            data.append(record(row, requested, ranked, state))

    for name, data in samples.items():
        stats = [r["candidate"] for r in data]
        p95 = {k: sorted(r[k] for r in stats)[math.ceil(.95 * len(stats)) - 1]
               for k in ("targets", "windows", "tokens")}
        blob = b"".join(map(encode, data))
        report = dict(rule=name, stage="explore", n_queries=len(data),
                      n_sources=len({r["source"] for r in data}), per_query_sha256=digest(blob),
                      candidate=summarize(stats, seed_stats), p95=p95,
                      vs_full=comparison(data, samples["full"]))
        write_once(OUTPUT/name/"per_query.jsonl.gz", gzip.compress(blob, mtime=0))
        write_once(OUTPUT/name/"metrics.json", pretty(report))
        print(name, report["candidate"], report["vs_full"]["overall"])


def read(name, report):
    blob = gzip.decompress((OUTPUT/name/"per_query.jsonl.gz").read_bytes())
    require(digest(blob) == report["per_query_sha256"], "Detail changed")
    return [json.loads(line) for line in blob.splitlines()]


def ledger():
    def report(name):
        return json.loads((OUTPUT/name/"metrics.json").read_bytes())

    official = report("final")
    require(official["submission"] == bon.fingerprint(ROLE/"submission"), "Submission changed")
    primary = read(m.RULE, report(m.RULE))
    for a, b in zip(primary, read("final", official), strict=True):
        require(all(a[k] == b[k] for k in ("qid", "source", "requested", "ranking"))
                and all(a["candidate"][k] == v for k, v in b["candidate"].items()),
                "Official trial differs from sweep")
    comparisons = {}
    entries = []
    for name in CONTROLS + VARIANTS:
        metrics = report(name)
        if name in CONTROLS:
            base = read(name, metrics)
            comparisons[name] = paired(primary, base, with_ci=True)
        if name == m.RULE:
            continue
        kind = "control" if name in CONTROLS else "variant"
        entries.append(dict(name=name, kind=kind, evidence=f"artifacts/{name}/metrics.json",
                            **{k: metrics["candidate"][k] for k in METRICS}))
    entries.append(dict(name="final", kind="primary", evidence="artifacts/final/metrics.json",
                        **{k: official["metrics"]["candidate"][k] for k in METRICS}))
    write_once(OUTPUT/"paired.json", pretty(dict(rule=m.RULE, vs_controls=comparisons)))
    write_once(OUTPUT/"ledger.json", pretty(entries))
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("sweep", "ledger"))
    args = parser.parse_args()
    bon.check_rules(bon.folder("r003"))
    if args.action == "sweep":
        sweep()
    else:
        ledger()
