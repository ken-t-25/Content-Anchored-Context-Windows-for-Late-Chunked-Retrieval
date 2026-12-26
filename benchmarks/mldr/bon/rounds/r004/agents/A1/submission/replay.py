"""Explore replay. Run from this repository using Python 3.11 -B."""
import gzip
import json
import math
import sys
from pathlib import Path

import method as m

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4]))
import bon
from evaluate import measure
from panel import encode, load_part, pretty, require, write_once

ART = HERE.parent / "artifacts"
CONTROLS = ("H", "D", "L")
KEYS = ("ndcg10", "recall10", "hit1", "tokens")
EVIDENCE = "artifacts/rankings.jsonl.gz"


def means(items):
    return {k: sum(v[k] for v in items) / len(items) for k in KEYS}


def paired(after, before):
    result = {"n": len(after)}
    for key in ("ndcg10", "recall10", "hit1"):
        diff = [a[key] - b[key] for a, b in zip(after, before, strict=True)]
        result[key] = dict(win=sum(d > 0 for d in diff), loss=sum(d < 0 for d in diff),
                           delta=sum(diff) / len(after) if after else None)
    return result


def costs(items):
    report = {}
    for key in ("targets", "windows", "tokens", "active"):
        values = sorted(row[key] for row in items)
        report[key] = dict(mean=sum(values) / len(values),
                           p95=values[math.ceil(0.95 * len(values)) - 1],
                           total=sum(values))
    return report


def diagnose(rows, records, stats, selected):
    """No subgroup or case enters the rules or selection criterion."""
    subsets, examples = {}, {}
    fixed = best_fixed(stats)
    for i, (row, rec) in enumerate(zip(rows, records, strict=True)):
        x, gold = row["x"], row["gold"]
        ranks = rec["ranks"]
        h, cand = ranks["H"], ranks[selected]
        doc = m.document(h[0])
        ids = [c for c in m.plan(x) if m.document(c) == doc]
        dgap, _ = m._profile(ids, x["raw"])
        lgap, _ = m._profile(ids, row["local"])
        if len(ids) < 2:
            group = "single"
        elif ranks["D"][0] == ranks["L"][0]:
            group = "agree"
        elif min(dgap, lgap) <= 0.005:
            group = "conflict_near"
        elif max(dgap, lgap) >= 0.10:
            group = "conflict_extreme"
        else:
            group = "conflict_other"
        flags = [group]
        if len(ids) >= 2:
            flags.append("D_small" if dgap <= m.PIVOT else "D_large")
            flags.append("L_small" if lgap <= m.PIVOT else "L_large")
        if cand[0] != h[0]:
            flags.append("first_changed")
        if gold in ids and gold != h[0]:
            flags.append("recoverable_first")
        if gold == h[0] and len(ids) > 1:
            flags.append("at_risk_first")
        for flag in flags:
            subsets.setdefault(flag, []).append(i)
        for key, base in (("H", h), ("best_fixed", ranks[fixed])):
            if (cand[0] == gold) == (base[0] == gold):
                continue
            event = key + ("_win" if cand[0] == gold else "_loss")
            pair = (base[0], cand[0])
            examples.setdefault(event, []).append(dict(
                index=i, group=group, group_size=len(ids), D_gap=dgap, L_gap=lgap,
                D_shift=x["raw"][pair[1]] - x["raw"][pair[0]],
                L_shift=row["local"][pair[1]] - row["local"][pair[0]],
                w=m.weight(selected, ids, x["raw"], row["local"]),
                gold_before=base.index(gold) + 1 if gold in base else None,
                gold_after=cand.index(gold) + 1 if gold in cand else None))
    by_group = {k: paired([stats[selected][i] for i in idx], [stats["H"][i] for i in idx])
                for k, idx in subsets.items()}
    return by_group, {key: values[len(values) // 2] for key, values in examples.items()}


def best_fixed(stats):
    return max(m.FIXED, key=lambda name: means(stats[name])["ndcg10"])


def main():
    bon.check_rules(HERE.parents[2])
    rows = load_part("explore")
    names = [*CONTROLS, *m.FIXED, *m.ADAPTIVE]
    require(len(names) == len(set(names)) <= 11, "Duplicate or excessive settings")
    stats = {name: [] for name in names}
    records = []
    for row in rows:
        x = row["x"]
        requested = m.plan(x)
        local = {c: row["local"][c] for c in requested}
        require(len(local) == len(requested) <= 14, "Invalid requests")
        ranks = {}
        for name in names:
            order = m.arrange(x, local, name)
            seq = list(map(m.document, order))
            if name == "H":
                reference = seq
            require(seq == reference and set(order) == set(requested)
                    and len(order) == len(requested), "K or slot mismatch")
            ranks[name] = order[:10]
            stats[name].append(measure(row, ranks[name], requested))
        records.append(dict(qid=row["qid"], ranks=ranks))

    metrics = {name: means(items) for name, items in stats.items()}
    selected = max(m.ADAPTIVE, key=lambda name: (metrics[name]["ndcg10"], metrics[name]["hit1"]))
    fixed = best_fixed(stats)
    groups, examples = diagnose(rows, records, stats, selected)
    report = dict(queries=len(rows), sources=len({r["source"] for r in rows}),
                  selected=selected, best_fixed=fixed, costs=costs(stats[selected]),
                  vs_H={name: paired(items, stats["H"]) for name, items in stats.items()},
                  vs_fixed=paired(stats[selected], stats[fixed]), groups=groups,
                  median_event_by_panel_order=examples)
    for rec in records:
        rec["ranks"]["final"] = rec["ranks"].pop(selected)
    ledger = []
    for name in names:
        label = "final" if name == selected else name
        kind = "primary" if name == selected else "control" if name in CONTROLS else "variant"
        ledger.append(dict(name=label, kind=kind, **metrics[name], evidence=EVIDENCE))
    data = b"".join(encode(rec) for rec in records)
    write_once(ART / "rankings.jsonl.gz", gzip.compress(data, mtime=0))
    write_once(ART / "ledger.json", pretty(ledger))
    write_once(ART / "screen" / "diagnostics.json", pretty(report))
    print(json.dumps(dict(selected=selected, metrics=metrics, diagnostics=report)))
    if sys.argv[1:] != ["--screen"]:
        require(m.SELECTED == selected, "Frozen adaptive rule differs from screen")


if __name__ == "__main__":
    main()
