"""Audit five runs against the billed requests and write private ledger and diagnostics."""
import gzip
import json
from math import ceil
from pathlib import Path
from statistics import mean

import method as m
from fit import CONTROLS, FOLDS, partition
from evaluate import interval, measure, summarize
from panel import digest, load_part, pretty, require, write_once


ART = Path(__file__).resolve().parents[1] / "artifacts"


def compare(left, right, idx):
    delta = [left[i]["ndcg10"] - right[i]["ndcg10"] for i in idx]
    out = dict(n=len(idx), ndcg10=mean(left[i]["ndcg10"] for i in idx),
               delta_ndcg10=mean(delta), win=sum(x > 0 for x in delta), lose=sum(x < 0 for x in delta))
    for key in ("recall10", "hit1", "doc_hit"):
        out[key] = [sum(left[i][key] > right[i][key] for i in idx),
                    sum(left[i][key] < right[i][key] for i in idx)]
    return out


def main():
    rows = load_part("explore")
    sources = [r["source"] for r in rows]
    folds = partition(sources)
    idx = range(len(rows))
    right = [m.doc(r["x"]["seeds"][0]) == r["source"] for r in rows]
    base = [measure(r, r["x"]["seeds"], []) for r in rows]
    stats, summary, ledger = {}, {}, []
    for name in (*CONTROLS, "oof", "final"):
        path = ART / name
        data = gzip.decompress((path / "per_query.jsonl.gz").read_bytes())
        meta = json.loads((path / "metrics.json").read_bytes())
        require(meta["per_query_sha256"] == digest(data), "Invalid per-query data")
        metrics = meta["metrics"]["candidate"] if name == "final" else meta["metrics"]
        checked = []
        for i, (r, pred) in enumerate(zip(rows, map(json.loads, data.splitlines()), strict=True)):
            require(r["qid"] == pred["qid"] and r["source"] == pred["source"] == m.doc(r["gold"]),
                    "Identity mismatch")
            k, rank = pred["requested"], pred["ranking"]
            require(k == m.plan(r["x"]) and len(set(rank)) == len(rank) == 10 and set(rank) <= set(k),
                    "Invalid plan or ranking")
            require(name == "final" or pred["fold"] == folds[i], "Fold mismatch")
            scores = measure(r, rank, k)
            require(scores == pred["candidate"], "Score mismatch")
            docs = set(map(m.doc, rank))
            checked.append(dict(**scores, doc_hit=int(r["source"] in docs), docs=len(docs)))
        check = summarize(checked, base)
        require(all(check[k] == v for k, v in metrics.items()), "Summary mismatch")
        stats[name] = checked
        p95 = {k: sorted(d[k] for d in checked)[ceil(.95 * len(rows)) - 1]
               for k in ("targets", "windows", "tokens", "docs")}
        summary[name] = dict(metrics=check, p95=p95, hit1=sum(d["hit1"] for d in checked),
                             doc_hits=sum(d["doc_hit"] for d in checked))
        kind = "primary" if name == "final" else "variant" if name == "oof" else "control"
        ledger.append(dict(name=name, kind=kind, evidence=f"artifacts/{name}/metrics.json",
                           **{k: metrics[k] for k in ("ndcg10", "recall10", "hit1", "tokens")}))
    for name, values in stats.items():
        summary[name]["vs_full"] = compare(values, stats["full"], idx)
    oof, ref = stats["oof"], stats["full"]
    groups = {f"fold_{j}": [i for i in idx if folds[i] == j] for j in range(FOLDS)}
    groups.update({f"leader_correct_{v}": [i for i in idx if right[i] == v] for v in (True, False)})
    paired = {key: compare(oof, ref, ix) for key, ix in groups.items()}
    delta = [oof[i]["ndcg10"] - ref[i]["ndcg10"] for i in idx]
    cases = []
    for sign in (1, -1):
        for key in ("ndcg10", "recall10", "doc_hit"):
            i = max(idx, key=lambda j: sign * (oof[j][key] - ref[j][key]))
            if sign * (oof[i][key] - ref[i][key]) > 0:
                cases.append(dict(line=i + 1, signal=key, leader_correct=right[i],
                                  old=ref[i]["ndcg10"], new=oof[i]["ndcg10"]))
    report = dict(runs=summary, oof_vs_full=paired, ci95=interval(delta, sources), examples=cases)
    write_once(ART / "diagnostics" / "summary.json", pretty(report))
    write_once(ART / "ledger.json", pretty(ledger))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
