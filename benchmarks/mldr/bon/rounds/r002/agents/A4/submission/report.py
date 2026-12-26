"""Validate the official replay, build ledger and compare routes on matched queries."""
import gzip
import json
from collections import Counter

from replay import ART, POOLS, ROUTES, load_part, pretty, write_once


def load(name):
    with gzip.open(ART/name/"per_query.jsonl.gz") as f:
        return [json.loads(line) for line in f]


def report(primary):
    final = json.loads((ART/"final"/"metrics.json").read_bytes())["metrics"]["candidate"]
    ledger = []
    for name in ["independent", "rrf3", *(p+s for p in POOLS for s in ("_B", "_F"))]:
        stats = json.loads((ART/name/"metrics.json").read_bytes())
        if name == primary:
            assert all(stats[k] == v for k, v in final.items())
            kind, evidence = "primary", "final"
        else:
            kind = "variant" if name.endswith("_B") and name[:-2] in ROUTES else "control"
            evidence = name
        ledger.append(dict(name=name, kind=kind, evidence=f"artifacts/{evidence}/metrics.json",
                           **{k: stats[k] for k in ("ndcg10","recall10","hit1","tokens")}))
    rows, pred = load_part("explore"), load(primary)
    for x, y in zip(pred, load("final"), strict=True):
        assert all(x[k] == y[k] for k in ("qid","ranking","requested"))
    pairs = {}
    cases = {}
    for name in ["R_B","M_B","full_B","independent",primary[:-2]+"_F"]:
        metrics = Counter()
        for row, p, r in zip(rows, pred, load(name), strict=True):
            assert row["qid"] == p["qid"] == r["qid"]
            g = row["gold"]
            if name == "R_B":
                assert len(p["requested"]) == len(r["requested"])
            changed = set(p["requested"]) != set(r["requested"])
            metrics["pool_changed"] += changed
            metrics["rank_changed"] += p["ranking"] != r["ranking"]
            for k in ("ndcg10","recall10","hit1","doc_hit","selected_gold"):
                metrics[k+"_win"] += p[k] > r[k]
                metrics[k+"_loss"] += p[k] < r[k]
            if name == "R_B":
                if p["selected_gold"] != r["selected_gold"]:
                    metrics["new_gold_hit"] += p["recall10"]
                    metrics["old_gold_hit"] += r["recall10"]
                elif p["selected_gold"]:
                    metrics["common_gold_win"] += p["ndcg10"] > r["ndcg10"]
                    metrics["common_gold_loss"] += p["ndcg10"] < r["ndcg10"]
                for k in ("recall10", "doc_hit", "hit1"):
                    if p[k] != r[k]:
                        label = k+("_win" if p[k] > r[k] else "_loss")
                        def position(z):
                            return z["ranking"].index(g)+1 if g in z["ranking"] else None
                        cases.setdefault(label, dict(qid=p["qid"], pos=position(p), old_pos=position(r),
                            selected=p["selected_gold"], old_selected=r["selected_gold"],
                            available=g in row["x"]["raw"], seed=g in row["x"]["seeds"]))
        pairs[name] = dict(metrics)
    write_once(ART/"ledger.json", pretty(ledger))
    summary = dict(pairs=pairs,cases=cases)
    write_once(ART/"pairs.json",pretty(summary))
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    report("doc100_B")
