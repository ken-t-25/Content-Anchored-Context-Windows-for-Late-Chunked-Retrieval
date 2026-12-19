"""Rebuild one fixed model and all OOF evidence. --verify performs no writes."""
import argparse
import gzip
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

SUB = Path(__file__).resolve().parent
ART = SUB.parent / "artifacts"
BASE = SUB.parents[4]
sys.path.insert(0, str(BASE))

import bon
import evaluate
import fit
import method
from panel import digest, encode, load_part, pretty, require, write_once

KINDS = {"H": "control", "D": "control", "L": "control", "OOF": "oof", "final": "primary"}


def local_for(row, request):
    return {c: row["local"][c] for c in request}


def train(rows, requests, config):
    by_source = fit.make_folds([r["source"] for r in rows], config)
    folds = [by_source[r["source"]] for r in rows]
    groups = [fit.training_group(r["x"], local_for(r, k), r["gold"])
              for r, k in zip(rows, requests, strict=True)]
    identities = [[r["qid"], r["source"]] for r in rows]
    result = {}
    for split in [*range(config["folds"]), None]:
        held = [i for i, f in enumerate(folds) if f == split]
        train_ix = [i for i, f in enumerate(folds) if f != split]
        fitted = [i for i in train_ix if groups[i] is not None]
        require({rows[i]["source"] for i in train_ix}.isdisjoint(rows[i]["source"] for i in held),
                "Fold overlap")
        model = fit.fit([groups[i] for i in fitted], config)
        result[split] = dict(model=model, train=[identities[i] for i in train_ix],
                             held=[identities[i] for i in held], fitted=[identities[i] for i in fitted])
    return folds, result


def orders(x, local, oof, full):
    h = method.slots(x, local)
    rankings = dict(H=h, D=method.refill(x, h, {c: x["raw"][c] for c in local}),
                    L=method.refill(x, h, local),
                    OOF=method.learned_order(x, local, oof),
                    final=method.learned_order(x, local, full))
    for ranking in rankings.values():
        require(len(ranking) == len(local) and set(ranking) == set(local), "Incomplete K")
        require(list(map(method.doc, ranking)) == list(map(method.doc, h)), "Document order")
    return {name: rank[:10] for name, rank in rankings.items()}


def paired(metrics, name, ref, ix):
    result = {"n": len(ix)}
    for m in evaluate.METRICS:
        diff = [metrics[name][i][m] - metrics[ref][i][m] for i in ix]
        result[m] = dict(delta=sum(diff) / len(ix), won=sum(d > 0 for d in diff),
                         lost=sum(d < 0 for d in diff))
    return result


def profile(row, local, h):
    gold = row["gold"]
    if gold not in local:
        return "absent"
    if sum(method.doc(c) == method.doc(gold) for c in local) == 1:
        return "singleton"
    if method.doc(h[0]) != method.doc(gold):
        return "other_doc_first"
    return "right_first" if h[0] == gold else "wrong_within_first_doc"


def summarize(rows, requests, folds, models):
    metrics, strata, examples = defaultdict(list), defaultdict(list), {}
    shifts = Counter()
    lines = []
    for i, (row, k, f) in enumerate(zip(rows, requests, folds, strict=True)):
        x, gold = row["x"], row["gold"]
        local = local_for(row, k)
        weights = models[f]["model"]["weights"]
        ranks = orders(x, local, weights, models[None]["model"]["weights"])
        lines.append(encode(dict(qid=row["qid"], ranks=ranks)))
        for name, ranking in ranks.items():
            metrics[name].append(evaluate.measure(row, ranking, k))
        strata[profile(row, local, ranks["H"])].append(i)
        for key in ("hit1", "recall10"):
            change = metrics["OOF"][-1][key] - metrics["H"][-1][key]
            if not change:
                continue
            label = key + ("_won" if change > 0 else "_lost")
            position = 0 if key == "hit1" else -1
            better = ranks["OOF"] if change > 0 else ranks["H"]
            other = ranks["H"] if change > 0 else ranks["OOF"]
            rival = [c for c in other if method.doc(c) == method.doc(gold)][position]
            feats = method.features(x, local)
            diff = [a - b for a, b in zip(feats[gold], feats[rival], strict=True)]
            shifts[label + ("_gold_lower_D" if diff[0] < 0 else "_gold_higher_or_equal_D")] += 1
            if label not in examples:
                examples[label] = dict(line=i + 1, fold=f, gold_rank=better.index(gold) + 1,
                                       other_rank=other.index(gold) + 1 if gold in other else None,
                                       gold_minus_rival=diff, logit_terms=[a * b for a, b in
                                       zip(diff, weights, strict=True)])

    all_ix = range(len(rows))
    ledger = [dict(name=name, kind=kind, **{m: sum(r[m] for r in metrics[name]) / len(rows)
              for m in (*evaluate.METRICS, "tokens")}, evidence="artifacts/rankings.jsonl.gz")
              for name, kind in KINDS.items()]
    costs = {}
    for m in ("targets", "windows", "tokens", "active"):
        values = sorted(r[m] for r in metrics["H"])
        costs[m] = dict(mean=sum(values) / len(values), p95=values[math.ceil(0.95 * len(values)) - 1],
                        maximum=values[-1])
    unpooled = [sum(row["x"]["tokens"][c] for c in k) for row, k in zip(rows, requests, strict=True)]
    costs["tokens_before_dedup"] = sum(unpooled) / len(rows)
    costs["queries_with_duplicates"] = sum(m["windows"] < m["targets"] for m in metrics["H"])
    comparisons = {name: {ref: paired(metrics, name, ref, all_ix) for ref in ("H", "D", "L")}
                   for name in ("OOF", "final")}
    deltas = [o["ndcg10"] - h["ndcg10"] for h, o in zip(metrics["H"], metrics["OOF"], strict=True)]
    ci = evaluate.interval(deltas, [r["source"] for r in rows])
    by_fold = {}
    for f in sorted(set(folds)):
        ix = [i for i, value in enumerate(folds) if value == f]
        by_fold[f] = dict(train=len(models[f]["train"]), fitted=len(models[f]["fitted"]),
                          oof=sum(metrics["OOF"][i]["ndcg10"] for i in ix) / len(ix),
                          versus_H=paired(metrics, "OOF", "H", ix))
    by_group = {key: paired(metrics, "OOF", "H", ix) for key, ix in strata.items()}
    report = dict(n=len(rows), folds=by_fold, costs=costs, comparisons=comparisons,
                  oof_vs_H_ci95=ci, oof_vs_H_by_group=by_group, shifts=dict(shifts), examples=examples)
    return ledger, b"".join(lines), report


def main(verify):
    def emit(path, data):
        if verify:
            require(path.read_bytes() == data, "Reproduction mismatch in " + path.name)
        else:
            write_once(path, data)

    require(all(os.environ.get(k) == "1" for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                                   "OMP_NUM_THREADS")), "Use a single thread")
    bon.check_rules(SUB.parents[2])
    require(verify or not (ART / "final").exists(), "Use --verify after freezing")
    config_bytes = (SUB / "config.json").read_bytes()
    config = json.loads(config_bytes)
    require(tuple(config["features"]) == method.FEATURES, "Check feature definitions")
    rows = load_part("explore")
    require(all(method.doc(r["gold"]) == r["source"] for r in rows), "Check source IDs")
    requests = [method.plan(r["x"]) for r in rows]
    folds, models = train(rows, requests, config)
    ledger, lines, report = summarize(rows, requests, folds, models)
    for split, evidence in models.items():
        label = "full" if split is None else f"fold-{split}"
        emit(ART / "fit" / (label + ".json.gz"), gzip.compress(pretty(evidence), mtime=0))
    weights = pretty(models[None]["model"])
    report.update(config_sha256=digest(config_bytes), weights_sha256=digest(weights),
                  rankings_uncompressed_sha256=digest(lines))
    emit(SUB / "weights.bin", weights)
    emit(ART / "rankings.jsonl.gz", gzip.compress(lines, mtime=0))
    emit(ART / "ledger.json", pretty(ledger))
    emit(ART / "fit" / "report.json", pretty(report))
    print("Verified" if verify else "Built", len(rows), "rows", digest(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    main(parser.parse_args().verify)
