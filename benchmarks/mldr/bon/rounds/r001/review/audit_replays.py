"""r001. Cross-check the official files without importing any worker code."""
import argparse
import csv
import gzip
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RD = HERE.parent
sys.path.insert(0, str(RD.parents[1]))
import bon
from panel import digest, load_part, pretty, require, write_once
from evaluate import REFERENCE, reference


def read(path):
    return json.loads(path.read_bytes())


def emit(path, rows):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    write_once(path, out.getvalue().encode("utf-8"))


def metrics(row, top, paid):
    x = row["x"]
    pool = set(x["raw"])
    require(len(top) == len(set(top)) == 10 and set(top) <= pool, "Bad top ten")
    require(len(paid) == len(set(paid)) and set(paid) <= pool, "Bad request")
    by_sig = {}
    for c in paid:
        size = x["tokens"][c]
        require(0 < size <= 1024 and by_sig.setdefault(row["signatures"][c], size) == size,
                "Bad window accounting")
    gold = row["gold"]
    r = top.index(gold) + 1 if gold in top else 0
    return dict(ndcg10=1/math.log2(1+r) if r else 0., recall10=int(r > 0),
                hit1=int(r == 1), targets=len(paid), windows=len(by_sig),
                tokens=sum(by_sig.values()), active=int(bool(paid)))


def check(stat, m):
    for k, v in m.items():
        require(math.isclose(v, stat[k], abs_tol=1.e-12, rel_tol=0.), "Mismatch in "+k)


def verify_worker(code):
    seat = bon.seat(RD, code)
    receipt = read(RD/"runtime"/(code+"-received.json"))
    for f, h in receipt.items():
        require(digest((seat/f).read_bytes()) == h, "Changed received file "+f)
    for f in ("metrics.json", "per_query.jsonl.gz"):
        a = (seat/"artifacts/final"/f).read_bytes()
        b = (seat/"artifacts/main-check"/f).read_bytes()
        if f.endswith(".gz"):
            a, b = map(gzip.decompress, (a, b))
        require(a == b, "Main replay differs for "+code+" "+f)
    return len(receipt)


def read_lines(path, report):
    payload = gzip.decompress((path/"per_query.jsonl.gz").read_bytes())
    require(digest(payload) == report["per_query_sha256"], "Result digest")
    return [json.loads(r) for r in payload.splitlines()]


def summarize(name, vals, base):
    result = dict(method=name)
    for key in vals[0]:
        xs = [r[key] for r in vals]
        result[key] = sum(xs)/len(xs)
        if key in ("tokens", "windows"):
            result["p95_"+key] = int(np.quantile(xs, .95, method="inverted_cdf"))
            result["max_"+key] = max(xs)
    for k, a, b in (("ndcg10","better","worse"), ("recall10","rescued","lost"),
                    ("hit1","to_first","from_first")):
        result[a] = sum(x[k]>y[k] for x, y in zip(vals, base, strict=True))
        result[b] = sum(x[k]<y[k] for x, y in zip(vals, base, strict=True))
    return result


def audit(stage, codes):
    bon.main_only()
    bon.check_rules(RD)
    if stage == "validation":
        require(not codes, "Use exactly the recorded validation slate")
        slate = read(HERE/"validation-slate.json")
        collected = read(HERE/"validation.json")
        codes = list(slate["entries"])
        require(list(collected) == codes, "Incomplete validation")
    else:
        require(codes and len(set(codes)) == len(codes), "Name the seats to check")
    panel = load_part(stage)
    require(len({r["source"] for r in panel}) == len(panel), "Expected one query per source")
    stats = {b:[] for b in REFERENCE}
    for row in panel:
        x = row["x"]
        require(set(x) == {"text","raw","tokens","near","seeds"}, "Unexpected feature")
        require(len(x["seeds"]) == len(set(x["seeds"])) == 10, "Seed count")
        union = {c for s in x["seeds"] for c in x["near"][s]}
        require(all(s in x["near"][s] for s in x["seeds"]), "Missing seed")
        require(union == set(x["raw"]) == set(row["local"]) ==
                set(x["tokens"]) == set(row["signatures"]), "Pool mismatch")
        require(all(math.isfinite(v) for d in (x["raw"], row["local"]) for v in d.values()), "Bad score")
        for b in REFERENCE:
            stats[b].append(metrics(row, *reference(b, x, row["local"])))
    summaries = [summarize(b, stats[b], stats["independent"]) for b in REFERENCE]
    receipts = []
    for code in codes:
        nfiles = verify_worker(code)
        identity = bon.slate_entry(RD, code)
        if stage == "explore":
            path = bon.seat(RD, code)/"artifacts/main-check"
        else:
            path = HERE/"raw"/stage/code
            require(slate["entries"][code] == identity, "Changed candidate or report")
        record = read(path/"metrics.json")
        require(record["stage"] == stage and record["n_queries"] == record["n_sources"] == len(panel)
                and record["submission"] == identity["submission"]
                and record["split"] == digest(bon.LOCK.read_bytes()), "Metadata mismatch")
        if stage == "validation":
            require(record == collected[code], "Summary discrepancy")
        for b in summaries[:len(REFERENCE)]:
            m = record["metrics"][b["method"]]
            check(b, m)
        detail = read_lines(path, record)
        stats[code] = []
        for i, (row, out) in enumerate(zip(panel, detail, strict=True)):
            require((row["qid"],row["source"]) == (out["qid"],out["source"]), "Alignment error")
            for b in REFERENCE:
                require(abs(stats[b][i]["ndcg10"]-out[b]) < 1e-12, "Control mismatch")
            ranked, paid = out["ranking"], out["requested"]
            if code in ("A1","A2","A4"):
                require(set(paid) == set(row["x"]["raw"]), "Expected full pool")
            if code == "A5":
                x = row["x"]
                cutoff = x["raw"][x["seeds"][-1]]-.03
                expected = [k for k,v in x["raw"].items() if k in x["seeds"] or v>=cutoff]
                ordered = sorted(expected, key=lambda c:2*x["raw"][c]+row["local"][c],reverse=True)
                require(set(paid)==set(expected) and ranked==ordered[:10], "A5 changed allocation")
            if code == "A6":
                require(set(paid)==set(reference("cos3",row["x"],row["local"])[1]), "Expected Cos3 pool")
            if code == "A3":
                expected, used = reference("cos3" if paid else "independent",row["x"],row["local"])
                require(expected == ranked and set(used) == set(paid), "A3 changed ranker")
            m = metrics(row, ranked, paid)
            check(out["candidate"], m)
            stats[code].append(m)
        s = summarize(code, stats[code], stats["independent"])
        check(s, record["metrics"]["candidate"])
        for ref in REFERENCE:
            diff = [a["ndcg10"]-b["ndcg10"] for a,b in zip(stats[code], stats[ref], strict=True)]
            check(record["paired_ndcg10"][ref], dict(delta=sum(diff)/len(diff),
                  improved=sum(d>0 for d in diff), worsened=sum(d<0 for d in diff)))
        summaries.append(s)
        receipts.append(dict(seat=code, received_files=nfiles, **identity,
                             replay=record["per_query_sha256"], rows=len(detail)))
        print(stage, code, nfiles, len(detail), round(s["ndcg10"],6), "verified")
    if stage == "validation" or list(codes)==list(bon.plan_of(RD)["roles"]):
        emit(HERE/(stage+"-metrics.csv"), summaries)
        write_once(HERE/(stage+"-audit.json"), pretty(receipts))
    return panel, stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("explore","validation"))
    p.add_argument("agents", nargs="*")
    args = p.parse_args()
    audit(args.stage, args.agents)
