"""Recreate the three controls and the two estimators, always scoring all queries."""
import gzip
import json
from math import ceil

import method
from fit import ART, N_FOLDS, SUB, check_rules, example, load_part, pretty, require, split, write_once
from evaluate import measure
from panel import encode

NAMES = {"H": "control", "D": "control", "L": "control", "OOF": "oof", "final": "primary"}


def read_fit(rows, folds):
    """Reject omissions or substitutions of training, held-out and effective fit identities."""
    records = {}
    for i in [*range(N_FOLDS), None]:
        name = "full" if i is None else f"fold{i}"
        f = json.loads((ART / "fit" / (name + ".json")).read_bytes())
        require(f["fold"] == i and f["grad_norm"] <= 1e-8, "Bad fit")
        train = [r for r in rows if folds[r["source"]] != i]
        test = [r for r in rows if folds[r["source"]] == i]
        fitted = [r for r in train if example(r) is not None]
        for role, part in [("train", train), ("fit", fitted), ("heldout", test),
                           ("scored", rows if i is None else test)]:
            for key in ("qid", "source"):
                require(f[role + "_" + key + "s"] == [r[key] for r in part], "Identity mismatch")
        records[i] = f["weights"]
    require(list(method._weights()) == records[None], "Frozen model differs from full fit")
    return records


def predict(x, local, fold_weights):
    h = method.h_order(x, local)
    orders = {"H": h, "D": method.refill(x, local, h, (1., 0.)),
              "L": method.refill(x, local, h, (0., 1.)),
              "OOF": method.refill(x, local, h, fold_weights),
              "final": method.order(x, local)}
    slots = list(map(method.doc, h))
    for order in orders.values():
        require(len(order) == len(local) and set(order) == set(local), "Invalid order")
        require(list(map(method.doc, order)) == slots, "Document slots changed")
    return {name: order[:10] for name, order in orders.items()}


def quality(items, name):
    return {k: sum(i[name][k] for i in items) / len(items)
            for k in ("ndcg10", "recall10", "hit1", "tokens")}


def compare(items, name, ref):
    changes = {}
    for key, pair in [("ndcg10", ("wins", "losses")), ("recall10", ("in", "out")),
                      ("hit1", ("rescued1", "lost1"))]:
        diff = [i[name][key] - i[ref][key] for i in items]
        changes[pair[0]] = sum(d > 0 for d in diff)
        changes[pair[1]] = sum(d < 0 for d in diff)
        changes["delta_" + key] = sum(diff) / len(items)
    return changes


def describe(items):
    both = [i for i in items if not (i["D"]["hit1"] or i["L"]["hit1"])]
    return dict(n=len(items), quality={k: quality(items, k) for k in NAMES},
                vs_H={k: compare(items, k, "H") for k in NAMES if k != "H"},
                both_miss=dict(n=len(both), feasible=sum(i["feasible"] for i in both),
                               hit1={k: sum(i[k]["hit1"] for i in both) for k in NAMES},
                               new_vs_H={k: sum(i[k]["hit1"] and not i["H"]["hit1"] for i in both)
                                         for k in ("OOF", "final")}))


def costs(items):
    result = {}
    for key in ("targets", "windows", "tokens", "active", "raw_tokens"):
        v = sorted(i["H"][key] for i in items)
        result[key] = dict(mean=sum(v) / len(v), p95=v[ceil(.95 * len(v)) - 1], maximum=max(v))
    return result


def main():
    check_rules(SUB.parents[2])
    rows = load_part("explore")
    folds = split(rows)
    weights = read_fit(rows, folds)
    lines, metrics = [], []
    for row in rows:
        x = row["x"]
        k = method.plan(x)
        local = {c: row["local"][c] for c in k}
        fold = folds[row["source"]]
        ranks = predict(x, local, weights[fold])
        lines.append(encode(dict(qid=row["qid"], ranks=ranks)))
        # The native suffix and gold identities are for post-ranking diagnostics only.
        item = {name: measure(row, rank, k) for name, rank in ranks.items()}
        item["H"]["raw_tokens"] = sum(x["tokens"][c] for c in k)
        item.update(fold=fold, lead=int(row["gold"].rsplit("_", 1)[1]) == 0,
                    feasible=row["gold"] in k and method.doc(ranks["H"][0]) == row["source"])
        metrics.append(item)

    ledger = [dict(name=name, kind=kind, **quality(metrics, name), evidence="artifacts/rankings.jsonl.gz")
              for name, kind in NAMES.items()]
    stats = dict(all=describe(metrics), lead=describe([i for i in metrics if i["lead"]]),
                 body=describe([i for i in metrics if not i["lead"]]),
                 folds=[describe([m for m in metrics if m["fold"] == i]) for i in range(N_FOLDS)],
                 comparisons={name: {ref: compare(metrics, name, ref) for ref in ("H", "D", "L")}
                              for name in ("OOF", "final")}, costs=costs(metrics))
    write_once(ART / "rankings.jsonl.gz", gzip.compress(b"".join(lines), mtime=0))
    write_once(ART / "ledger.json", pretty(ledger))
    write_once(ART / "fit" / "diagnostics.json", pretty(stats))
    print(pretty(ledger).decode())


if __name__ == "__main__":
    main()
