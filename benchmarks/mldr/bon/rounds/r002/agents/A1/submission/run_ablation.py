"""Replay the eight prescribed A1 conditions, checking the official trial."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
import sys

import numpy as np

SUB = Path(__file__).resolve().parent
ROLE = SUB.parent
ROUND = ROLE.parents[1]
sys.path.insert(0, str(ROUND.parents[1]))
from bon import check_rules, fingerprint
from evaluate import load_method, measure, reference, summarize
from panel import LOCK, digest, encode, load_part, pretty, require, write_once

method = load_method(SUB)
POOLS = ("Full", "M", "R", "Cos3")
PRIMARY = "M_FB"
SCORES = ("ndcg10", "recall10", "hit1", "dochit10", "documents")


def requests(x):
    raw = x["raw"]
    seeds = set(x["seeds"])
    outside = sorted((c for c in raw if c not in seeds), key=raw.get, reverse=True)
    r = seeds.union(outside[:4])
    cos3 = seeds.union(*(x["near"][c] for c in x["seeds"][:3]))
    return {"Full": list(raw), "M": method.plan(x),
            "R": [c for c in raw if c in r], "Cos3": [c for c in raw if c in cos3]}


def by_document(order):
    groups = defaultdict(list)
    for c in order:
        groups[method.document(c)].append(c)
    return groups


def compare(a, b):
    counts = Counter()
    delta = Counter()
    for left, right in zip(a, b, strict=True):
        diff = left["ndcg10"] - right["ndcg10"]
        if diff:
            event = ("rescued" if not right["recall10"] else "lost" if not left["recall10"]
                     else "up" if diff > 0 else "down")
            counts[event] += 1
            delta[event] += diff
        for key in ("hit1", "dochit10"):
            if left[key] != right[key]:
                counts[key + ("_gain" if left[key] else "_loss")] += 1
    return dict(counts=counts, ndcg_contributions={k: v / len(a) for k, v in delta.items()},
                delta={k: sum(l[k] - r[k] for l, r in zip(a, b, strict=True)) / len(a)
                       for k in SCORES})


def replay(row, official):
    x = row["x"]
    require(row["qid"] == official["qid"] and row["source"] == official["source"], "Misaligned")
    require(method.document(row["gold"]) == str(row["source"]), "Gold source mismatch")
    require(set(x["raw"]) == {p for c in x["seeds"] for p in x["near"][c]}
            and all(method.document(p) == method.document(c)
                    for c in x["seeds"] for p in x["near"][c]), "Invalid one-step pool")
    pools = requests(x)
    ranks = {}
    measurements = {}

    def record(name, ranked, requested):
        require(len(set(ranked)) == len(ranked) == 10, "Bad ranking")
        docs = set(map(method.document, ranked))
        metrics = measure(row, ranked, requested)
        if name == PRIMARY:
            require(requested == official["requested"] and ranked == official["ranking"]
                    and metrics == official["candidate"], "Trial mismatch")
        ranks[name] = ranked
        measurements[name] = dict(metrics, dochit10=int(str(row["source"]) in docs),
                                  documents=len(docs))

    for name in ("independent", "rrf3"):
        ranked, used = reference(name, x, row["local"])
        pools[name] = used
        record(name, ranked, used)
    for name in POOLS:
        used = pools[name]
        local = {c: row["local"][c] for c in used}
        plain = method.order(x, local, False)
        bonus = method.order(x, local, True)
        require(len(used) == len(set(used)) and set(plain) == set(bonus) == set(used)
                and by_document(plain) == by_document(bonus), "Pool or within-source order changed")
        if name in ("Full", "Cos3"):
            ref = "cos10" if name == "Full" else "cos3"
            require((plain[:10], used) == reference(ref, x, row["local"]), "Cos reference changed")
        record(name + "_F", plain[:10], used)
        record(name + "_FB", bonus[:10], used)

    return dict(qid=row["qid"], requested=pools, ranking=ranks, metrics=measurements)


def main(tag):
    check_rules(ROUND)
    root = ROLE / "artifacts"
    trial = root / tag
    out = root / (tag + "-ablation")
    require(not out.exists(), "Choose a fresh trial tag")
    rows = load_part("explore")
    final = json.loads((trial / "metrics.json").read_bytes())
    require(final["stage"] == "explore" and final["submission"] == fingerprint(SUB)
            and final["split"] == digest(LOCK.read_bytes()), "Trial identity changed")
    official = gzip.decompress((trial / "per_query.jsonl.gz").read_bytes())
    require(digest(official) == final["per_query_sha256"], "Trial records changed")
    stats = defaultdict(list)
    counts = Counter()
    examples = {}
    payload = bytearray()
    for i, (row, line) in enumerate(zip(rows, official.splitlines(), strict=True), 1):
        result = replay(row, json.loads(line))
        payload.extend(encode(result))
        for name, m in result["metrics"].items():
            stats[name].append(m)
        metrics = result["metrics"]
        full, margin = metrics["Full_FB"], metrics[PRIMARY]
        plain = metrics["M_F"]
        dropped = row["gold"] not in result["requested"]["M"]
        if full["recall10"]:
            require(bool(margin["recall10"]) == (not dropped), "Unexpected subset change")
            for ref in ("independent", "Full_F"):
                if not metrics[ref]["recall10"]:
                    counts["rescued_vs_" + ref] += 1
                    counts["dropped_vs_" + ref] += int(dropped)
        gap = row["x"]["raw"][row["x"]["seeds"][9]] - row["x"]["raw"].get(row["gold"], -10)
        if full["recall10"] and dropped:
            counts["gap_03_05" if gap <= .05 else "gap_05_10" if gap <= .10 else "gap_gt_10"] += 1
        if not margin["recall10"]:
            counts["outside_full" if row["gold"] not in row["x"]["raw"] else
                   "outside_M" if dropped else "ranked_below_10"] += 1
        events = dict(bonus_rescue=margin["recall10"] > plain["recall10"],
                      bonus_loss=margin["recall10"] < plain["recall10"],
                      first_loss=margin["hit1"] < plain["hit1"],
                      source_loss=margin["dochit10"] < plain["dochit10"],
                      dropped_bonus=full["recall10"] and dropped and not metrics["Full_F"]["recall10"])
        for event, active in events.items():
            if active and event not in examples:
                gold = row["gold"]
                examples[event] = dict(line=i, gap=gap if gold in row["x"]["raw"] else None,
                    positions={name: ranked.index(gold) + 1 if gold in ranked else None
                               for name, ranked in result["ranking"].items()})
    summary = {}
    ledger = []
    for name, records in stats.items():
        m = summarize(records, stats["independent"])
        ref = {PRIMARY: "candidate", "Full_F": "cos10", "Cos3_F": "cos3",
               "independent": "independent", "rrf3": "rrf3"}.get(name)
        if ref:
            require(all(m[k] == v for k, v in final["metrics"][ref].items()), "Summary mismatch")
        m["p95"] = {k: float(np.percentile([r[k] for r in records], 95))
                    for k in ("targets", "windows", "tokens")}
        summary[name] = m
        path = (trial if name == PRIMARY else out) / "metrics.json"
        ledger.append(dict(name=name, kind="primary" if name == PRIMARY else "control",
                           evidence=path.relative_to(ROLE).as_posix(),
                           **{k: m[k] for k in ("ndcg10", "recall10", "hit1", "tokens")}))
    pairs = {p: compare(stats[p + "_FB"], stats[p + "_F"]) for p in POOLS}
    for ref in ("Full_FB", "independent"):
        pairs["M_FB_vs_" + ref] = compare(stats[PRIMARY], stats[ref])
    interaction = {k: pairs["M"]["delta"][k] - pairs["Full"]["delta"][k] for k in SCORES}
    report = dict(n=len(rows), submission=final["submission"], split=final["split"],
                  per_query_sha256=digest(payload), metrics=summary, bonus_and_contrasts=pairs,
                  M_minus_Full_bonus=interaction, failures=counts, examples=examples)
    write_once(out / "per_query.jsonl.gz", gzip.compress(bytes(payload), compresslevel=3, mtime=0))
    write_once(out / "metrics.json", pretty(report))
    write_once((root if tag == "final" else out) / "ledger.json", pretty(ledger))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", help="Existing official explore trial ID")
    tag = parser.parse_args().tag
    require(re.fullmatch("[a-z0-9][a-z0-9_-]{0,31}", tag), "Invalid tag")
    main(tag)
