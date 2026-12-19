"""Offline r005-A5 ledger and diagnostics. Uses only the assigned explore split."""
import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = HERE.parent / "artifacts"
BON = HERE.parents[4]
sys.path.insert(0, str(BON))
import bon
from evaluate import interval, load_method, measure
from panel import encode, load_part, pretty, require, write_once

# Seven one-factor variants around a single, fixed primary. In the strict
# consensus branch d > 0, so infinite contraction disables the delta test.
VARIANTS = {
    "all_text": dict(short=False),
    "any_winner": dict(consensus=False),
    "all_margins": dict(limit=math.inf),
    "half_gap": dict(limit=0.012),
    "double_gap": dict(limit=0.048),
    "twice_local": dict(contraction=0.5),
    "blind_swap": dict(contraction=math.inf),
}
CONTROLS = ("H", "D", "L")
NAMES = [*CONTROLS, *VARIANTS, "final"]


def doc(c):
    return c.rsplit("_", 1)[0]


def p95(values):
    return sorted(values)[math.ceil(len(values) * .95) - 1]


def paired(scores, name, reference, indices):
    pairs = [(scores[name][i], scores[reference][i]) for i in indices]
    result = {"n": len(indices)}
    for key in ("ndcg10", "recall10", "hit1"):
        delta = [v[key] - r[key] for v, r in pairs]
        result[key] = dict(mean=sum(v[key] for v, _ in pairs) / len(pairs),
                           delta=sum(delta) / len(delta),
                           wins=sum(d > 0 for d in delta), losses=sum(d < 0 for d in delta))
    return result


def run():
    bon.check_rules(bon.folder("r005"))
    candidate = load_method(HERE)
    rows = load_part("explore")
    scores = defaultdict(list)
    groups = defaultdict(list)
    examples = {}
    evidence = []
    for i, row in enumerate(rows):
        x = row["x"]
        raw = x["raw"]
        requested = candidate.plan(x)
        require(len(requested) == len(set(requested)) and set(requested) <= set(raw), "bad K")
        local = {c: row["local"][c] for c in requested}
        full = {name: candidate._arrange(x, local, mode=name) for name in CONTROLS}
        for name, options in VARIANTS.items():
            full[name] = candidate._arrange(x, local, **options)
        full["final"] = candidate.order(x, local)
        slots = list(map(doc, full["H"]))
        ranks = {}
        for name, ranking in full.items():
            require(set(ranking) == set(requested) and list(map(doc, ranking)) == slots, "bad slots")
            ranks[name] = ranking[:10]
            scores[name].append(measure(row, ranks[name], requested))
        require(ranks["final"] == candidate.rank(x, local), "order/rank mismatch")
        evidence.append(encode({"qid": row["qid"], "ranks": ranks}))

        gold = row["gold"]
        region = "head" if gold.rsplit("_", 1)[1] == "0" else "body"
        groups[region].append(i)
        h = full["H"]
        a = h[0]
        in_doc = [c for c in h if doc(c) == doc(a)]
        if len(in_doc) > 1:
            b = in_doc[1]
            gap = (2 * raw[a] + local[a]) - (2 * raw[b] + local[b])
            strength = "near" if gap < .024 else "middle" if gap < .06 else "wide"
        else:
            strength = "single"
        groups[strength].append(i)
        d, l = full["D"][0], full["L"][0]
        if d == l == gold:
            groups["both_hit"].append(i)
        if gold not in (d, l):
            groups["both_miss"].append(i)
            if gold in in_doc:
                groups["both_miss_reachable"].append(i)
                groups["consensus_wrong" if d == l else "different_wrong"].append(i)
                if any(raw[c] > raw[gold] and local[c] > local[gold] for c in in_doc):
                    groups["dominated"].append(i)
        if ranks["H"] != ranks["final"]:
            groups["changed_top10"].append(i)
        if ranks["final"][0] != a:
            groups["changed_first"].append(i)
            groups[region + "_changed_first"].append(i)
            tag = "rescue" if b == gold else "loss" if a == gold else "neutral"
            examples.setdefault(region + "_" + tag,
                                dict(index=i, qid=row["qid"], old=[raw[a], local[a]],
                                     new=[raw[b], local[b]], words=len(x["text"].split()),
                                     old_rank=h.index(gold)+1 if gold in h[:10] else None,
                                     new_rank=full["final"].index(gold)+1
                                     if gold in ranks["final"] else None))
    count = len(rows)
    idx = range(count)
    ledger = []
    for name in NAMES:
        kind = "control" if name in CONTROLS else "variant" if name in VARIANTS else "primary"
        metrics = {k: sum(v[k] for v in scores[name]) / count
                   for k in ("ndcg10", "recall10", "hit1", "tokens")}
        ledger.append(dict(name=name, kind=kind, **metrics, evidence="artifacts/rankings.jsonl.gz"))
    detail = dict(versus_h={n: paired(scores, n, "H", idx) for n in NAMES},
                  primary_vs={n: paired(scores, "final", n, idx) for n in CONTROLS},
                  subsets={tag: {n: paired(scores, n, "H", subset) for n in NAMES}
                           for tag, subset in groups.items()},
                  cost={}, examples=examples)
    for key in ("tokens", "windows", "targets", "active"):
        values = [v[key] for v in scores["final"]]
        detail["cost"][key] = {"mean": sum(values) / count, "p95": p95(values), "max": max(values)}
    detail["ci95_vs_h"] = interval(
        [v["ndcg10"] - b["ndcg10"] for v, b in zip(scores["final"], scores["H"], strict=True)],
        [r["source"] for r in rows])
    write_once(ART / "rankings.jsonl.gz", gzip.compress(b"".join(evidence), mtime=0))
    write_once(ART / "ledger.json", pretty(ledger))
    write_once(ART / "diagnostics" / "summary.json", pretty(detail))
    print(json.dumps(dict(ledger=ledger, costs=detail["cost"], ci=detail["ci95_vs_h"]), indent=2))
    for name, stats in detail["versus_h"].items():
        print(name, "vs H", stats, "body", detail["subsets"]["body"][name]["ndcg10"])
    print("Final vs", detail["primary_vs"])
    for tag, subset in detail["subsets"].items():
        print(tag, subset["final"])
    print("Examples", sorted(examples))


if __name__ == "__main__":
    run()
