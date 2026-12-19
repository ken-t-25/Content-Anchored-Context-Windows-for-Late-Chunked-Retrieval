"""Collect all rankings, summary and evidence for A2 using explore only."""
import gzip
import json
from fractions import Fraction
from collections import Counter, defaultdict
from pathlib import Path
import sys

import method

ROLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROLE.parents[3]))
from bon import check_rules
from evaluate import measure
from panel import digest, encode, load_part, pretty, write_once

CONTROLS = ("H", "D", "L")
SETTINGS = {"raw_gap": ("raw_gap", 0.5), "local_gap": ("local_gap", 0.5),
            "final": ("local_excess", 0.5), "debit": ("debit", 0.5),
            "credit": ("credit", 0.5), "both": ("both", 0.5),
            "corroborated": ("corroborated", 0.5), "selective": ("selective", 0.5)}
OUT = ROLE / "artifacts"
EVIDENCE = "artifacts/rankings.jsonl.gz"


def rankings(x, local):
    full = {name: method.rerank(x, local, name) for name in CONTROLS}
    for name, (mode, strength) in SETTINGS.items():
        full[name] = method.rerank(x, local, mode, strength)
    assert full["final"] == method.order(x, local)
    assert method.rank(x, local) == full["final"][:10]
    slots = list(map(method.doc, full["H"]))
    for seq in full.values():
        assert sorted(seq) == sorted(local)
        assert list(map(method.doc, seq)) == slots
    return {name: seq[:10] for name, seq in full.items()}


def average(values):
    return sum(values)/len(values)


def difference(pairs):
    diffs = [m["ndcg10"] - r["ndcg10"] for m, r in pairs]
    return dict(n=len(pairs), delta=average(diffs), wins=sum(d > 0 for d in diffs),
                losses=sum(d < 0 for d in diffs),
                hit_up=sum(m["hit1"] > r["hit1"] for m, r in pairs),
                hit_down=sum(m["hit1"] < r["hit1"] for m, r in pairs),
                in10=sum(m["recall10"] > r["recall10"] for m, r in pairs),
                out10=sum(m["recall10"] < r["recall10"] for m, r in pairs))


def mix_possible(pool, raw, local, gold):
    """Feasibility only. Intersect inequalities in wD + (1-w)L, accounting for ties."""
    lower, upper = Fraction(0), Fraction(1)
    strict_lower = strict_upper = False
    earlier = True
    for c in pool:
        if c == gold:
            earlier = False
            continue
        d = Fraction(raw[gold]) - Fraction(raw[c])
        l = Fraction(local[gold]) - Fraction(local[c])
        if d == l:
            if l < 0 or (earlier and l == 0):
                return False
            continue
        crossover = -l / (d - l)
        if d > l and crossover >= lower:
            strict_lower = earlier or (crossover == lower and strict_lower)
            lower = crossover
        if d < l and crossover <= upper:
            strict_upper = earlier or (crossover == upper and strict_upper)
            upper = crossover
    return lower < upper or (lower == upper and not (strict_lower or strict_upper))


def diagnostics(rows, output, stats):
    groups = defaultdict(list)
    tallies = Counter()
    examples = {}
    requests = []
    for i, (row, item) in enumerate(zip(rows, output, strict=True)):
        gold = row["gold"]
        x = row["x"]
        requested = method.plan(x)
        raw = x["raw"]
        local = {c: row["local"][c] for c in requested}
        doc = method.doc
        h = method.rerank(x, local, "H")
        order = method.order(x, local)
        assert order[:10] == item["ranks"]["final"]
        assert doc(gold) == row["source"]
        adj = method.edges(x, requested)
        requests.append(sum(x["tokens"][c] for c in requested))
        groups["all"].append(i)
        groups["first" if gold.endswith("_0") else "body"].append(i)
        tallies["top_changed"] += h[0] != order[0]
        tallies["changed10"] += h[:10] != order[:10]
        tallies["changed_full"] += h != order
        tallies["duplicate_windows"] += stats["H"][i]["targets"] > stats["H"][i]["windows"]
        tallies["edge_missing_nodes"] += sum(not a for a in adj.values())
        tallies["edges"] += sum(len(a) for a in adj.values()) // 2
        tallies["edge_mentions"] += sum(j != c and j in adj for c in x["seeds"] for j in x["near"][c])
        tallies["pool"] += len(requested)
        reachable = gold in local and doc(h[0]) == doc(gold)
        pool = [c for c in raw if c in local and doc(c) == doc(gold)]
        if reachable and len(pool) > 1:
            rival = next(c for c in h if c in pool and c != gold)
            visible = rival in adj[gold]
            adjacent = abs(int(rival.rsplit("_", 1)[1]) - int(gold.rsplit("_", 1)[1])) == 1
            assert not visible or adjacent
            groups["adjacent" if adjacent else "nonadjacent"].append(i)
            groups["edge" if visible else "no_edge"].append(i)
        else:
            groups["other"].append(i)
        ranks = item["ranks"]
        missed = all(ranks[name][0] != gold for name in ("D", "L"))
        if missed:
            groups["both_miss"].append(i)
            if reachable:
                groups["reachable"].append(i)
                possible = mix_possible(pool, raw, local, gold)
                groups["possible" if possible else "impossible"].append(i)
        gain = order[0] == gold and h[0] != gold
        loss = h[0] == gold and order[0] != gold
        if gain or loss:
            key = ("gain" if gain else "loss") + ("_miss" if missed else "")
            old, new = h[0], order[0]
            tallies["direct_" + key] += int(new in adj[old])
            if key not in examples:
                evidence = {c: dict(D=raw[c], L=local[c], F=2*raw[c]+local[c],
                                     correction=.5*method.adjustment(c, adj, raw, local, "local_excess"))
                            for c in (old, new, *sorted(adj[old]))}
                examples[key] = dict(qid=row["qid"], gold=gold, old=old, new=new,
                                     first=gold.endswith("_0"), evidence=evidence)
    def costs(values):
        return dict(mean=average(values), p95=sorted(values)[(95*len(values)+99)//100-1],
                    maximum=max(values))
    costs_summary = {k: costs([m[k] for m in stats["H"]]) for k in ("targets","windows","tokens")}
    costs_summary["before_dedup"] = costs(requests)
    details = {"counts": dict(tallies), "costs": costs_summary, "examples": examples}
    for name, indices in groups.items():
        comp = difference([(stats["final"][i], stats["H"][i]) for i in indices])
        comp["hit_H"] = sum(stats["H"][i]["hit1"] for i in indices)
        comp["hit_final"] = sum(stats["final"][i]["hit1"] for i in indices)
        details[name] = comp
    return details


def verify_screens(output):
    # The provisional name "final" differed between pilot phases. These are
    # aliases of settings in the unified ledger, not additional candidates.
    first = {"H", "D", "L", "raw_gap", "local_gap", "local_excess", "debit", "credit", "both"}
    for phase, modes, alias in (("screen", first, "both"),
                                ("screen2", first | {"corroborated", "selective"}, "selective")):
        history = OUT / phase / "rankings.jsonl.gz"
        if history.exists():
            with gzip.open(history, "rt", encoding="utf-8") as f:
                for record, line in zip(output, f, strict=True):
                    remap = {"local_excess" if k == "final" else k: v for k, v in record["ranks"].items()}
                    original = {"final" if k == alias else k: remap[k] for k in modes}
                    assert json.loads(line) == dict(qid=record["qid"], ranks=original)


def run():
    check_rules(ROLE.parents[1])
    rows = load_part("explore")
    assert len(rows) == len({r["source"] for r in rows}) == 4396
    assert len(SETTINGS) <= 8
    output = []
    names = [*CONTROLS, *SETTINGS]
    stats = {name: [] for name in names}
    for row in rows:
        x = row["x"]
        requested = method.plan(x)
        assert len(requested) == len(set(requested))
        local = {c: row["local"][c] for c in requested}
        ranks = rankings(x, local)
        output.append(dict(qid=row["qid"], ranks=ranks))
        for name in names:
            stats[name].append(measure(row, ranks[name], requested))
    ledger = []
    metrics = ("ndcg10", "recall10", "hit1", "tokens")
    for name in names:
        kind = "control" if name in CONTROLS else "primary" if name == "final" else "variant"
        item = {k: average([m[k] for m in stats[name]]) for k in metrics}
        ledger.append(dict(name=name, kind=kind, evidence=EVIDENCE, **item))
    raw = b"".join(encode(item) for item in output)
    verify_screens(output)
    details = diagnostics(rows, output, stats)
    write_once(OUT / "details.json", pretty(details))
    write_once(ROLE / EVIDENCE, gzip.compress(raw, mtime=0))
    write_once(OUT / "ledger.json", pretty(ledger))
    print("rankings payload", digest(raw))
    groups = {"all": list(range(len(rows))), "first": [], "body": []}
    for i, row in enumerate(rows):
        groups["first" if row["gold"].endswith("_0") else "body"].append(i)
    summary = {}
    for item in ledger:
        name = item["name"]
        diag = {group: difference([(stats[name][i], stats["H"][i]) for i in indices])
                for group, indices in groups.items()}
        summary[name] = diag
        print(name, *(round(item[m], 8) for m in metrics), diag["all"])
    write_once(OUT / "diagnostics.json", pretty(summary))


if __name__ == "__main__":
    run()
