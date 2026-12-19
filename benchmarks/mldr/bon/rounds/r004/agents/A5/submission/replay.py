"""Rebuild or check the explore ledger. Run from the project root with Python 3.11."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import sys

import method

SEAT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SEAT.parents[3]))
from evaluate import interval, measure
from panel import digest, encode, load_part, pretty, require, write_once

OUT = SEAT / "artifacts"
EVIDENCE = "artifacts/rankings.jsonl.gz"
CONTROLS = ("H", "D", "L")


def adjustments(text):
    n, definition, number = method.question(text)
    short = 0 < n < 8
    medium = 8 <= n < 12
    primary = method.bonus(text)
    return {
        "flat": 0.03,
        "brief": 0.06 if short else 0.0,
        "length": 0.06 if short else 0.03 if medium else 0.0,
        "definition": 0.03 if definition and n < 12 and not number else 0.0,
        "allow_digits": 0.06 if short else 0.03 if medium and definition else 0.0,
        "longer": 0.03 if 12 <= n < 14 and definition and not number else primary,
        "signed": -0.015 if n >= 12 and number else primary,
        "final": primary,
    }


def evaluate_all(x, local, requested):
    scores, slots = method.base(x, local)
    full = {"H": slots}
    for key, values in (("D", x["raw"]), ("L", local)):
        full[key] = method.refill(slots, {c: values[c] for c in scores})
    for name, adjustment in adjustments(x["text"]).items():
        full[name] = method.rerank(x, scores, slots, adjustment)
    require(full["final"] == method.order(x, local), "Primary order mismatch")
    require(full["final"][:10] == method.rank(x, local), "Primary top 10 mismatch")
    expected = list(map(method.doc, slots))
    for sequence in full.values():
        require(len(sequence) == len(requested) == len(set(requested)) and
                set(sequence) == set(requested), "Invalid K permutation")
        require(list(map(method.doc, sequence)) == expected, "Different H document slots")
    return {key: ids[:10] for key, ids in full.items()}


def deltas(metrics, reference):
    result = Counter()
    for a, b in zip(metrics, reference, strict=True):
        for metric, label in (("ndcg10", "ndcg"), ("recall10", "recall"), ("hit1", "first")):
            delta = a[metric] - b[metric]
            result[label + "_plus"] += int(delta > 0)
            result[label + "_minus"] += int(delta < 0)
            result["delta_" + metric] += delta / len(metrics)
    return dict(result)


def p95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def diagnose(row, ranks, requested, scores, subsets, cases, partition):
    x, gold = row["x"], row["gold"]
    before, after = ranks["H"], ranks["final"]
    if gold not in requested:
        category = "outside_K"
    elif method.doc(gold) != method.doc(before[0]):
        category = "wrong_top_doc"
    elif gold == before[0]:
        category = "hit"
    else:
        category = "wrong_top_chunk"
    partition[category] += 1
    n, definition, number = method.question(x["text"])
    bucket = ("empty" if not n else "digits" if number else "short" if n < 8 else
              "medium_definition" if definition and n < 12 else "other")
    first_plus = int(gold == after[0] and gold != before[0])
    first_minus = int(gold == before[0] and gold != after[0])
    for name in ("all", bucket):
        counts = subsets[name]
        counts["n"] += 1
        counts["reranked"] += int(before != after)
        counts["first_changed"] += int(before[0] != after[0])
        counts["first_plus"] += first_plus
        counts["first_minus"] += first_minus
        counts["recall_plus"] += int(gold in after and gold not in before)
        counts["recall_minus"] += int(gold in before and gold not in after)
        counts["ndcg_plus"] += int(gold in after and (gold not in before or
                                                       after.index(gold) < before.index(gold)))
        counts["ndcg_minus"] += int(gold in before and (gold not in after or
                                                         after.index(gold) > before.index(gold)))
    for event, occurred in (("first_plus", first_plus), ("first_minus", first_minus),
                            ("recall_plus", gold in after and gold not in before),
                            ("recall_minus", gold in before and gold not in after)):
        if occurred and bucket + "_" + event not in cases:
            cases[bucket + "_" + event] = {
                "n_words": n, "definition": definition,
                "rank_h": before.index(gold) + 1 if gold in before else None,
                "rank_final": after.index(gold) + 1 if gold in after else None,
                "first_gap": scores[before[0]] - scores[after[0]],
                "bonus": method.bonus(x["text"]),
            }


def main(check=False):
    rows = load_part("explore")
    all_metrics = defaultdict(list)
    lines = []
    subsets, cases, partition = defaultdict(Counter), {}, Counter()
    if check:
        raw = gzip.decompress((OUT / "final/per_query.jsonl.gz").read_bytes())
        official = json.loads((OUT / "final/metrics.json").read_bytes())
        require(digest(raw) == official["per_query_sha256"], "Official fingerprint mismatch")
        records = [json.loads(line) for line in raw.splitlines()]
        require(len(records) == len(rows), "Different sample sizes")
    for index, row in enumerate(rows):
        x = row["x"]
        requested = method.plan(x)
        local = {c: row["local"][c] for c in requested}
        ranks = evaluate_all(x, local, requested)
        for key, ids in ranks.items():
            all_metrics[key].append(measure(row, ids, requested))
        lines.append(encode({"qid": row["qid"], "ranks": ranks}))
        scores, _ = method.base(x, local)
        diagnose(row, ranks, requested, scores, subsets, cases, partition)
        if check:
            actual = records[index]
            require((actual["qid"], actual["ranking"], actual["requested"], actual["candidate"]) ==
                    (row["qid"], ranks["final"], requested, all_metrics["final"][-1]),
                    "Mismatch with official replay")

    sources = [row["source"] for row in rows]
    primary = all_metrics["final"]
    details = {
        "n_queries": len(rows), "n_sources": len(set(sources)),
        "H_partition": dict(partition), "subsets": dict(subsets), "examples": cases,
        "cost": {k: {"mean": sum(m[k] for m in primary) / len(primary),
                     "p95": p95([m[k] for m in primary]), "max": max(m[k] for m in primary)}
                 for k in ("targets", "windows", "tokens", "active")},
        "vs_H": {}, "final_vs_controls": {},
    }
    ledger = []
    for key, metrics in all_metrics.items():
        means = {k: sum(m[k] for m in metrics) / len(metrics)
                 for k in ("ndcg10", "recall10", "hit1", "tokens")}
        kind = "primary" if key == "final" else "control" if key in CONTROLS else "variant"
        ledger.append(dict(name=key, kind=kind, **means, evidence=EVIDENCE))
        details["vs_H"][key] = deltas(metrics, all_metrics["H"])
        if key in CONTROLS:
            compare = deltas(primary, metrics)
            diff = [a["ndcg10"] - b["ndcg10"] for a, b in zip(primary, metrics, strict=True)]
            compare["ci95_ndcg10"] = interval(diff, sources, reps=10000)
            details["final_vs_controls"][key] = compare
    payload = b"".join(lines)
    if check:
        require((OUT / "ledger.json").read_bytes() == pretty(ledger), "Ledger mismatch")
        require(gzip.decompress((SEAT / EVIDENCE).read_bytes()) == payload, "Rankings mismatch")
        require((OUT / "diagnostics.json").read_bytes() == pretty(details), "Diagnostics mismatch")
        print("Official and exploratory replay match for", len(rows), "queries")
    else:
        write_once(SEAT / EVIDENCE, gzip.compress(payload, compresslevel=6, mtime=0))
        write_once(OUT / "ledger.json", pretty(ledger))
        write_once(OUT / "diagnostics.json", pretty(details))
        print(json.dumps({"ledger": ledger, **details}, indent=2))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check", action="store_true", help="Compare archives and official final")
    main(args.parse_args().check)
