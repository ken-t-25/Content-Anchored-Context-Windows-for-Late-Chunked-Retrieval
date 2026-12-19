"""Reproduce all A3 settings using only the locked explore panel."""
import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import method as m

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[5]))
from bon import check_rules, fingerprint
from evaluate import measure
from panel import digest, encode, load_part, pretty, require, write_once

OUT = HERE.parents[1] / "artifacts"
CONTROLS = ("H", "D", "L")
VARIANTS = ("P", "joint", "conflict", "end_conflict", "end_strong", "all_docs")
NAMES = CONTROLS + VARIANTS + ("final",)
QUALITY = ("ndcg10", "recall10", "hit1")


def alternatives(x, local):
    _, h, groups = m._layout(x, local)
    out = {"H": h}
    for name, score in (("D", x["raw"]), ("L", local)):
        out[name] = m._refill(h, {d: sorted(cs, key=score.get, reverse=True)
                                  for d, cs in groups.items()})
    _, proposed = m._proposals(x, local)
    out["P"] = m._refill(h, proposed)
    a, b = h[0], out["P"][0]
    doc = m._doc(a)
    dd = x["raw"][a] - x["raw"][b]
    dl = local[a] - local[b]
    end = a in x["near"] and x["near"][a][-1] == a
    conflict = dd * dl < 0
    gates = {
        "joint": dd >= 0 and dl >= 0,
        "conflict": conflict,
        "end_conflict": end and conflict,
        "end_strong": end and 2 * dd > m.END_PENALTY / 2,
    }
    for name, veto in gates.items():
        if veto and a != b:
            forced = {**proposed, doc: [a] + [c for c in proposed[doc] if c != a]}
            out[name] = m._refill(h, forced)
        else:
            out[name] = out["P"]
    # Same guard at the first slot of each document, beyond global rank one.
    guarded = {}
    for c in h:
        d = m._doc(c)
        if d not in guarded:
            picks = proposed[d]
            if m._protect(c, picks[0], x, local):
                picks = [c] + [k for k in picks if k != c]
            guarded[d] = picks
    out["all_docs"] = m._refill(h, guarded)
    out["final"] = m.order(x, local)
    slots = list(map(m._doc, h))
    for name, order in out.items():
        require(set(order) == set(local) and list(map(m._doc, order)) == slots, name)
    require(out["final"][:10] == m.rank(x, local), "rank must be an order prefix")
    return {name: order[:10] for name, order in out.items()}


def groups_for(row, ranks, local):
    gold, x = row["gold"], row["x"]
    yield "all"
    yield "head" if int(gold.rsplit("_", 1)[1]) == 0 else "body"
    if gold in x["near"] and x["near"][gold][-1] == gold:
        yield "known_end"
    if gold not in (ranks["D"][0], ranks["L"][0]):
        yield "both_wrong"
        if gold in local and m._doc(gold) == m._doc(ranks["H"][0]):
            yield "both_wrong_eligible"
            raw = x["raw"]
            if any(m._doc(c) == m._doc(gold) and raw[c] >= raw[gold]
                   and local[c] >= local[gold] and (raw[c] > raw[gold] or local[c] > local[gold])
                   for c in local):
                yield "dominated"


def mean(values):
    return sum(values) / len(values)


def aggregate(items, idx):
    return {k: mean([items[i][k] for i in idx]) for k in QUALITY}


def paired(test, base, idx):
    diff = [test[i]["ndcg10"] - base[i]["ndcg10"] for i in idx]
    result = dict(delta=mean(diff), wins=sum(d > 0 for d in diff), losses=sum(d < 0 for d in diff))
    for key in ("hit1", "recall10"):
        result[key] = [sum(test[i][key] > base[i][key] for i in idx),
                       sum(test[i][key] < base[i][key] for i in idx)]
    return result


def budget(values):
    return dict(mean=mean(values), p95=sorted(values)[math.ceil(len(values) * .95) - 1],
                maximum=max(values))


def spot(row, ranks, local):
    gold = row["gold"]
    a, b, c = (ranks[name][0] for name in ("H", "P", "final"))
    if a == b:
        return None
    x = row["x"]
    status = "rescue" if b == gold else ("loss" if a == gold else "neither")
    positions = {k: (v.index(gold) + 1 if gold in v else None) for k, v in ranks.items()}
    return dict(qid=row["qid"], P_event=status, veto=c == a,
                end=a in x["near"] and x["near"][a][-1] == a,
                d_gap=x["raw"][a] - x["raw"][b], l_gap=local[a] - local[b],
                gold_positions=positions)


def main():
    check_rules(HERE.parents[3])
    rows = load_part("explore")
    require(len(rows) == len(set(r["source"] for r in rows)) == 4396, "panel mismatch")
    scores = defaultdict(list)
    details, changes, nominal, requests = [], [], [], []
    cohorts = defaultdict(list)
    for i, row in enumerate(rows):
        x = row["x"]
        requested = m.plan(x)
        requests.append(requested)
        require(len(requested) == len(set(requested)) == min(14, len(x["raw"])), "bad K")
        local = {c: row["local"][c] for c in requested}
        nominal.append(sum(x["tokens"][c] for c in requested))
        ranks = alternatives(x, local)
        details.append(dict(qid=row["qid"], ranks=ranks))
        for name in NAMES:
            scores[name].append(measure(row, ranks[name], requested))
        for group in groups_for(row, ranks, local):
            cohorts[group].append(i)
        change = spot(row, ranks, local)
        if change is not None:
            changes.append(change)
    ledger = []
    for name in NAMES:
        kind = "control" if name in CONTROLS else "primary" if name == "final" else "variant"
        entry = aggregate(scores[name], cohorts["all"])
        ledger.append(dict(name=name, kind=kind, **entry,
                           tokens=mean([v["tokens"] for v in scores[name]]),
                           evidence="artifacts/rankings.jsonl.gz"))
    summary = {}
    for group, idx in cohorts.items():
        summary[group] = dict(n=len(idx), methods={})
        for name in NAMES:
            summary[group]["methods"][name] = dict(
                **aggregate(scores[name], idx),
                vs_H=paired(scores[name], scores["H"], idx),
                vs_P=paired(scores[name], scores["P"], idx),
                first_changes=sum(details[i]["ranks"][name][0] != details[i]["ranks"]["H"][0]
                                  for i in idx),
                hit_count=sum(scores[name][i]["hit1"] for i in idx),
            )
    cost = {k: budget([v[k] for v in scores["final"]])
            for k in ("targets", "windows", "tokens", "active")}
    cost["tokens_before_deduplication"] = budget(nominal)
    report = dict(stage="explore", submission=fingerprint(HERE.parent), cohorts=summary,
                  cost=cost, pair_count_order=["gains", "losses"])
    evidence = b"".join(map(encode, details))
    report["rankings_sha256_uncompressed"] = digest(evidence)
    write_once(OUT / "rankings.jsonl.gz", gzip.compress(evidence, mtime=0))
    write_once(OUT / "ledger.json", pretty(ledger))
    write_once(OUT / "analysis.json", pretty(report))
    write_once(OUT / "changes.jsonl.gz", gzip.compress(b"".join(map(encode, changes)), mtime=0))
    if "--check" in sys.argv:
        official = json.loads((OUT / "final" / "metrics.json").read_bytes())
        require(official["submission"] == report["submission"], "submission mismatch")
        raw = gzip.decompress((OUT / "final" / "per_query.jsonl.gz").read_bytes())
        require(digest(raw) == official["per_query_sha256"], "official file mismatch")
        for i, (item, line) in enumerate(zip(details, raw.splitlines(), strict=True)):
            ref = json.loads(line)
            require(item["qid"] == ref["qid"] and item["ranks"]["final"] == ref["ranking"]
                    and scores["final"][i] == ref["candidate"]
                    and requests[i] == ref["requested"], "official prediction mismatch")
        print("Checked all official rankings, requests and metrics.")
    print("Submission", report["submission"])
    print("Cost", cost)
    for name, record in summary["all"]["methods"].items():
        print(name, record)
    for group, record in summary.items():
        print(group, record["n"], record["methods"]["final"])


if __name__ == "__main__":
    main()
