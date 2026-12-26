"""Reproduce the eight rule settings and three controls on explore only."""

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import method

ROLE = Path(__file__).resolve().parents[1]
BON = ROLE.parents[3]
sys.path.insert(0, str(BON))
from bon import check_rules
from evaluate import METRICS, interval, measure
from panel import encode, load_part, pretty, write_once

# Use labels only to evaluate the resulting orders. No thresholds are learned.
RULES = {
    "tail06": (0.00, 0.06, False),
    "tail12": (0.00, 0.12, False),
    "lead02": (0.02, 0.00, False),
    "lead06": (0.06, 0.00, False),
    "adjacent06": (0.06, 0.00, True),
    "both02": (0.02, 0.06, False),
    "boundary06": (0.06, 0.06, True),
    "boundary02": (0.02, 0.06, True),
}
CONTROLS = ("H", "D", "L")


def orders(x, local):
    state = method.layout(x, local)
    h, groups, _ = state
    yield "H", h
    yield "D", method.refill(h, groups, x["raw"])
    yield "L", method.refill(h, groups, local)
    for name, rule in RULES.items():
        yield name, method.boundaries(x, state, *rule)


def compare(pairs):
    def counts(metric):
        diffs = [m[metric] - base[metric] for m, base in pairs]
        return [sum(v > 0 for v in diffs), sum(v < 0 for v in diffs)]

    return dict(n=len(pairs), delta_ndcg10=sum(
        m["ndcg10"] - base["ndcg10"] for m, base in pairs
    ) / len(pairs), **{m: counts(m) for m in METRICS})


def groups_for_report(row, k, h):
    # Diagnostic labels only. Check the convention against all visible boundaries.
    x, gold = row["x"], row["gold"]
    for seed, near in x["near"].items():
        assert seed.endswith("_0") == (near[0] == seed)
    if gold.endswith("_0"):
        yield "gold_at_start"
    else:
        yield "gold_elsewhere"
        if gold in x["near"] and x["near"][gold][-1] == gold:
            yield "gold_confirmed_end"
        else:
            yield "other_nonstart"
    if gold not in x["near"]:
        yield "gold_not_seed"
    n = sum(method.doc(c) == method.doc(gold) for c in k)
    yield ("absent", "single", "multi")[min(n, 2)]
    if gold in k:
        yield "reachable"
        if method.doc(h[0]) == method.doc(gold):
            yield "top_doc_reachable"
    else:
        yield "unreachable"


def replay():
    check_rules(ROLE.parents[1])
    rows = load_part("explore")
    assert len(rows) == len({row["source"] for row in rows}) == 4396
    primary, = [k for k, v in RULES.items() if v == method.FINAL]
    names = [*CONTROLS, *("final" if k == primary else k for k in RULES)]
    scores = {name: [] for name in names}
    costs = {k: [] for k in ("targets", "windows", "tokens", "active", "before_dedup")}
    by_group = {}
    payload = bytearray()
    for row in rows:
        x = row["x"]
        k = method.plan(x)
        assert len(k) == len(set(k)) == min(14, len(x["raw"]))
        local = {c: row["local"][c] for c in k}
        ranks = {}
        for label, order in orders(x, local):
            name = "final" if label == primary else label
            if name == "H":
                h = order
            if name == "final":
                assert order == method.order(x, local)
                assert order[:10] == method.rank(x, local)
            assert len(order) == len(k) and set(order) == set(k)
            assert list(map(method.doc, h)) == list(map(method.doc, order))
            ranks[name] = order[:10]
            scores[name].append(measure(row, ranks[name], k))
        payload += encode(dict(qid=row["qid"], ranks=ranks))
        for key, values in costs.items():
            if key == "before_dedup":
                values.append(sum(x["tokens"][c] for c in k))
            else:
                values.append(scores["H"][-1][key])
        for group in groups_for_report(row, k, h):
            by_group.setdefault(group, []).append((scores["final"][-1], scores["H"][-1]))

    ledger = []
    for name, records in scores.items():
        kind = "control" if name in CONTROLS else "primary" if name == "final" else "variant"
        means = {m: sum(r[m] for r in records) / len(rows) for m in (*METRICS, "tokens")}
        ledger.append(dict(name=name, kind=kind, **means, evidence="artifacts/rankings.jsonl.gz"))
    stats = dict(
        selected=primary,
        exploratory_ndcg10_ci95_versus_H={
            name: interval(
                [a["ndcg10"] - h["ndcg10"] for a, h in zip(scores[name], scores["H"], strict=True)],
                [r["source"] for r in rows],
            ) for name in ("tail06", "both02", "boundary06", "final")
        },
        versus_H={n: compare(list(zip(v, scores["H"], strict=True))) for n, v in scores.items()},
        final_versus={n: compare(list(zip(scores["final"], scores[n], strict=True)))
                      for n in CONTROLS},
        final_versus_H_by_group={g: compare(p) for g, p in by_group.items()},
        cost={n: dict(mean=sum(v)/len(v), p95=sorted(v)[math.ceil(0.95*len(v))-1], max=max(v))
              for n, v in costs.items()},
    )
    return ledger, payload, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="Save the complete explore replay once")
    args = parser.parse_args()
    ledger, payload, stats = replay()
    print(json.dumps(ledger, indent=2))
    print(json.dumps(stats, indent=2))
    if args.write:
        dest = ROLE / "artifacts"
        write_once(dest / "rankings.jsonl.gz", gzip.compress(payload, mtime=0))
        write_once(dest / "ledger.json", pretty(ledger))
        write_once(dest / "diagnostics.json", pretty(stats))
