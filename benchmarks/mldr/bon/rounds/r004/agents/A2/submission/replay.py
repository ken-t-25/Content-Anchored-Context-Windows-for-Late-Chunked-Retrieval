"""r004 A2. Read only explore. The predictor only receives x and requested scores."""
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import method

SEAT = Path(__file__).resolve().parents[1]
BON = SEAT.parents[3]
sys.path.insert(0, str(BON))
import bon
from evaluate import interval, measure
from panel import encode, load_part, pretty, write_once


def controls(x, local):
    h, fusion = method.layout(x, local)
    d = method.refill(h, {c: x["raw"][c] for c in fusion})
    l = method.refill(h, {c: local[c] for c in fusion})
    return {"H": h, "D": d, "L": l}


def relation(a, b):
    if method.doc(a) != method.doc(b):
        return "other-doc"
    if a == b:
        return "same"
    if abs(int(a.rsplit("_", 1)[1]) - int(b.rsplit("_", 1)[1])) == 1:
        return "adjacent"
    return "distant"


def explore():
    bon.check_rules(bon.folder("r004"))
    rows = load_part("explore")
    assert len(rows) == len({row["source"] for row in rows}) == 4396
    assert len({row["qid"] for row in rows}) == len(rows)
    for row in rows:
        x = row["x"]
        k = method.plan(x)
        local = {c: row["local"][c] for c in k}
        yield row, k, local, controls(x, local)


def before_variants():
    """Inspect H/D/L to motivate the directions of neighboring-score contrasts."""
    outdir = SEAT / "artifacts" / "controls"
    data = []
    stats = defaultdict(Counter)
    error = Counter()
    for row, k, local, comparisons in explore():
        gold = row["gold"]
        h = comparisons["H"][0]
        if gold in k:
            error[relation(h, gold)] += 1
        else:
            error["outside-k"] += 1
        ranks = {name: order[:10] for name, order in comparisons.items()}
        for name, ranked in ranks.items():
            scores = measure(row, ranked, k)
            stats[name].update(scores)
            if (h == gold) != (ranked[0] == gold):
                key = "save-" if ranked[0] == gold else "loss-"
                stats[name][key + relation(h, ranked[0])] += 1
        data.append(encode(dict(qid=row["qid"], ranks=ranks)))
    print(error)
    for name, counts in stats.items():
        print(name, counts)
    write_once(outdir / "rankings.jsonl.gz", gzip.compress(b"".join(data), mtime=0))
    write_once(outdir / "totals.json", pretty({"sums": stats, "H_errors": error}))


# First six settings, opposite directions and their separate components.
INITIAL = {
    "raw_up": (1, 0), "raw_down": (-1, 0),
    "local_up": (0, 1), "local_down": (0, -1),
    "both_up": (1, 1), "both_down": (-1, -1),
}


def variants(row, k, local, comparisons, include_adjacent=False):
    x = row["x"]
    h, fusion = method.layout(x, local)
    out = dict(comparisons)
    for name, setting in INITIAL.items():
        out[name] = method.contrast(x, local, h, fusion, *setting)
    if include_adjacent:
        out["inferred"] = method.adjacent(x, local, "complete")
        out["final"] = method.order(x, local)
        assert out["final"][:10] == method.rank(x, local)
    docs = list(map(method.doc, h))
    for name, order in out.items():
        assert set(order) == set(k) and len(order) == len(k), name
        assert list(map(method.doc, order)) == docs, name
    return {name: order[:10] for name, order in out.items()}


def paired(gold, ref, alt, a, b):
    tag = Counter()
    tag["delta"] = b["ndcg10"] - a["ndcg10"]
    tag["win"] = int(tag["delta"] > 0)
    tag["loss"] = int(tag["delta"] < 0)
    tag["entry"] = int(gold in alt and gold not in ref)
    tag["exit"] = int(gold in ref and gold not in alt)
    tag["save"] = int(gold == alt[0] and gold != ref[0])
    tag["hurt"] = int(gold == ref[0] and gold != alt[0])
    if ref[0] != alt[0]:
        rel = relation(ref[0], alt[0])
        tag["switch-" + rel] = 1
        if tag["save"]:
            tag["save-" + rel] = 1
        if tag["hurt"]:
            tag["hurt-" + rel] = 1
    return tag


def first_six():
    outdir = SEAT / "artifacts" / "six"
    data = []
    sums = defaultdict(Counter)
    changes = defaultdict(Counter)
    for row, k, local, comparisons in explore():
        ranks = variants(row, k, local, comparisons)
        ref = ranks["H"]
        a = measure(row, ref, k)
        for name, alt in ranks.items():
            b = measure(row, alt, k)
            sums[name].update(b)
            changes[name].update(paired(row["gold"], ref, alt, a, b))
        data.append(encode(dict(qid=row["qid"], ranks=ranks)))
    for name in sums:
        print(name, round(sums[name]["ndcg10"]/len(data), 7), sums[name]["hit1"], dict(changes[name]))
    write_once(outdir / "rankings.jsonl.gz", gzip.compress(b"".join(data), mtime=0))
    write_once(outdir / "totals.json", pretty({"sums": sums, "vs_H": changes}))


def at_boundary(x, c):
    if c.endswith("_0"):
        return "start"
    if c in x["near"]:
        return "end" if x["near"][c][-1] == c else "interior"
    return "unresolved"


def diagnostic(row, local, ranks, stats):
    x, z = row["x"], row["gold"]
    h = ranks["H"][0]
    for name in ("local_down", "inferred", "final"):
        alt = ranks[name][0]
        if h == alt or z not in (h, alt):
            continue
        rel = relation(h, alt)
        sign = "hurt" if h == z else "save"
        key = f"{name} {rel} "
        stats[key + at_boundary(x, h) + " to " + at_boundary(x, alt)][sign] += 1
        up = local[alt] > x["raw"][alt]
        stats[key + ("challenger-up" if up else "challenger-not-up")][sign] += 1


def run_all():
    outdir = SEAT / "artifacts"
    summary = defaultdict(Counter)
    changes = defaultdict(Counter)
    positions = defaultdict(Counter)
    costs = defaultdict(list)
    differences = []
    sources = []
    data = []
    examples = {}
    counts = Counter()
    for row, k, local, comparisons in explore():
        x, z = row["x"], row["gold"]
        ranks = variants(row, k, local, comparisons, include_adjacent=True)
        ref, final = ranks["H"], ranks["final"]
        a = measure(row, ref, k)
        for name, alt in ranks.items():
            b = measure(row, alt, k)
            summary[name].update(b)
            tag = paired(z, ref, alt, a, b)
            changes[name].update(tag)
            if name == "final":
                differences.append(tag["delta"])
                sources.append(row["source"])
                for key in ("save", "hurt", "entry", "exit"):
                    if tag[key] and key not in examples:
                        examples[key] = {
                            "explore_line": len(data) + 1,
                            "H_rank": ref.index(z) + 1 if z in ref else None,
                            "final_rank": final.index(z) + 1 if z in final else None,
                            "from": at_boundary(x, ref[0]), "to": at_boundary(x, final[0]),
                            "D_prefers": "H" if x["raw"][ref[0]] > x["raw"][final[0]] else "final/tie",
                            "L_prefers": "H" if local[ref[0]] > local[final[0]] else "final/tie",
                        }
        diagnostic(row, local, ranks, positions)
        counts["inferred_changed"] += int(ranks["inferred"] != final)
        counts["list_changed"] += int(ref != final)
        counts["K_missing_labels"] += int(z not in k)
        graph = method.edges(x, local)
        counts["isolated_targets"] += sum(not any(v in local for v in ns) for ns in graph.values())
        counts["explicit_edges"] += sum(v in local for ns in graph.values() for v in ns) // 2
        counts["numeric_edges"] += sum(relation(j, i) == "adjacent" for j in k for i in k if i < j)
        for key in ("tokens", "targets", "windows", "active"):
            costs[key].append(a[key])
        costs["before_dedup"].append(sum(x["tokens"][v] for v in k))
        data.append(encode(dict(qid=row["qid"], ranks=ranks)))
    n = len(data)
    ledger = []
    for name, values in summary.items():
        kind = "primary" if name == "final" else "control" if name in ("H", "D", "L") else "variant"
        ledger.append(dict(name=name, kind=kind, evidence="artifacts/rankings.jsonl.gz",
                           **{m: values[m] / n for m in ("ndcg10", "recall10", "hit1", "tokens")}))
        changes[name]["delta"] /= n
    price = {m: dict(mean=sum(v) / n, total=sum(v), p95=sorted(v)[math.ceil(0.95*n)-1], max=max(v))
             for m, v in costs.items()}
    report = dict(n=n, counts=counts, costs=price, vs_H=changes, first_changes=positions,
                  paired_ndcg_interval=interval(differences, sources), examples=examples)
    write_once(outdir / "rankings.jsonl.gz", gzip.compress(b"".join(data), mtime=0))
    write_once(outdir / "ledger.json", pretty(ledger))
    write_once(outdir / "diagnostics.json", pretty(report))
    print(json.dumps(ledger, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["controls"]:
        before_variants()
    elif sys.argv[1:] == ["six"]:
        first_six()
    elif sys.argv[1:] == []:
        run_all()
    else:
        raise SystemExit("Run without arguments, or pass controls or six")

