"""Offline explore diagnostics. Predict independently before scoring with labels."""
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

SUB = Path(__file__).resolve().parent
ROLE = SUB.parent
ROUND = ROLE.parents[1]
ART = ROLE / "artifacts"
sys.path.insert(0, str(ROUND.parents[1]))
import bon
import evaluate
from panel import digest, encode, load_part, pretty, require, write_once

CONFIG = json.loads((SUB / "config.json").read_bytes())
PARAM = CONFIG["policy"]
NAMES = CONFIG["controls"] + [CONFIG["primary"]]
PAIRS = [("final", ref) for ref in CONFIG["controls"]] + [("P", "H"), ("G", "closed")]


def controls(row):
    """Reconstruct H, P, closed and G from the round definition, without method.py."""
    x = row["x"]
    raw, seeds, near = x["raw"], x["seeds"], x["near"]
    doc = {c: c.rpartition("_")[0] for c in raw}
    t = raw[seeds[-1]]
    by_doc = defaultdict(list)
    for s in seeds:
        by_doc[doc[s]].append(s)
    g = {d: max(0.0, max(raw[s] for s in ss) - t) for d, ss in by_doc.items()}
    first = {d: near[ss[0]][0] == ss[0] for d, ss in by_doc.items()}
    extra = sorted((c for c in raw if c not in near), key=lambda c: -raw[c] - g[doc[c]])
    k = seeds + extra[:PARAM["EXTRAS"]]
    m = [c for c in raw if c in seeds or raw[c] >= t - PARAM["MARGIN"]]
    closed = sorted(m, key=lambda c: -(3 * raw[c] + 3 * g[doc[c]]))[:10]
    active = raw[seeds[0]] - raw[seeds[1]] <= PARAM["GAP"]
    requests = dict(H=k, P=k, closed=[], G=k if active else [])

    f = {c: 2 * raw[c] + row["local"][c] for c in raw if c in k}
    h = sorted(f, key=lambda c: -(f[c] + (3 * g[doc[c]] + PARAM["FIRST_DOC"] * first[doc[c]])))
    p = h.copy()
    for d, ss in by_doc.items():
        chunks = [c for c in f if doc[c] == d]
        adjusted = {c: f[c] for c in chunks}
        for s in ss:
            if near[s][0] == s and len(chunks) > 1:
                others = sorted((c for c in chunks if c != s), key=f.get, reverse=True)
                if others[0] == near[s][1]:
                    adjusted[s] += PARAM["FIRST_CHUNK"]
            if near[s][-1] == s:
                adjusted[s] -= PARAM["LAST_PENALTY"]
        slots = [i for i, c in enumerate(h) if doc[c] == d]
        for i, c in zip(slots, sorted(chunks, key=adjusted.get, reverse=True), strict=True):
            p[i] = c
    ranks = dict(H=h[:10], P=p[:10], closed=closed, G=h[:10] if active else closed)
    # Diagnostic only. Compare the two individual winners for the first H slot.
    group = [c for c in f if doc[c] == doc[h[0]]]
    winners = (max(group, key=raw.get), max(group, key=row["local"].get))
    return ranks, requests, winners, len(m) - len(seeds)


def score(row, method):
    ranking, request = evaluate.predict(method, row)
    ranks, requests, winners, admitted = controls(row)
    active = bool(requests["G"])
    require(list(request) == requests["G"], "Different requests from G")
    require(ranking == ranks["P" if active else "G"], "Wrong gate output")
    ranks["final"], requests["final"] = ranking, list(request)
    x = row["x"]
    stats = {}
    for name in NAMES:
        evaluate.unique_ids(ranks[name], set(x["raw"]), name)
        require(len(ranks[name]) == 10, "Wrong length")
        stats[name] = evaluate.measure(row, ranks[name], requests[name])
    for field in ("tokens", "targets", "active", "windows"):
        require(stats["final"][field] == stats["G"][field], "Unmatched cost")

    # Position information and labels are used only after rankings are complete.
    gold = row["gold"]
    position = "head" if gold.rsplit("_", 1)[1] == "0" else "body"
    last = gold in x["near"] and x["near"][gold][-1] == gold
    gate = "open" if active else "shut"
    groups = ["all", gate, position, gate + "_" + position]
    if last:
        groups.extend(["last_seed", gate + "_last_seed"])
    rank_pair = tuple(ranks[n].index(gold) + 1 if gold in ranks[n] else 0 for n in ("H", "P"))
    record = dict(stats=stats, groups=groups, extra_raw=len(x["raw"]) - len(x["seeds"]),
                  extra_m=admitted, different=ranks["final"] != ranks["G"],
                  both_wrong=gold not in winners, hp=rank_pair)
    return record, dict(qid=row["qid"], ranks=ranks), requests["final"]


def cost(values):
    return dict(mean=sum(values) / len(values), p95=sorted(values)[math.ceil(.95 * len(values)) - 1],
                maximum=max(values))


def summarize(records):
    count = len(records)
    methods = {}
    pairs = {}
    for name in NAMES:
        ms = [r["stats"][name] for r in records]
        methods[name] = {k: sum(m[k] for m in ms) / count for k in (*evaluate.METRICS, "active")}
        for k in ("targets", "windows", "tokens"):
            methods[name][k] = cost([m[k] for m in ms])
    for a, b in PAIRS:
        deltas = {k: [r["stats"][a][k] - r["stats"][b][k] for r in records]
                  for k in evaluate.METRICS}
        pairs[a + "-" + b] = {
            k: dict(mean=sum(v) / count, wins=sum(d > 0 for d in v), losses=sum(d < 0 for d in v))
            for k, v in deltas.items()}
    return dict(n=count, methods=methods, pairs=pairs,
                extra_raw=cost([r["extra_raw"] for r in records]),
                extra_m=cost([r["extra_m"] for r in records]),
                different_from_G=sum(r["different"] for r in records),
                both_wrong=sum(r["both_wrong"] for r in records),
                P_first_when_both_wrong=sum(r["both_wrong"] and r["hp"][1] == 1 for r in records),
                hp_changes=dict(Counter(f"{a}->{b}" for a, b in (r["hp"] for r in records) if a != b)))


def main():
    bon.check_rules(ROUND)
    require((ROUND.name, ROLE.name) == (CONFIG["round"], CONFIG["seat"]), "Wrong round or seat")
    method = evaluate.load_method(SUB)
    for field, value in PARAM.items():
        require(getattr(method, field) == value, "Configuration mismatch")
    rows = load_part("explore")
    grouped = defaultdict(list)
    evidence = bytearray()
    official = ART / CONFIG["primary"]
    if official.exists():
        trial = json.loads((official / "metrics.json").read_bytes())
        data = gzip.decompress((official / "per_query.jsonl.gz").read_bytes())
        require(trial["submission"] == bon.fingerprint(SUB) and trial["per_query_sha256"] == digest(data),
                "Wrong official evidence")
        prior = [json.loads(line) for line in data.splitlines()]
        require(len(prior) == len(rows), "Trial count mismatch")
    else:
        prior = None

    for i, row in enumerate(rows):
        record, item, request = score(row, method)
        evidence.extend(encode(item))
        for group in record["groups"]:
            grouped[group].append(record)
        if prior is not None:
            out = prior[i]
            require((out["qid"], out["source"], out["ranking"], out["requested"], out["candidate"]) ==
                    (row["qid"], row["source"], item["ranks"]["final"], request, record["stats"]["final"]),
                    "Mismatch with official replay")

    report = {group: summarize(records) for group, records in grouped.items()}
    for a, b in (("final", "G"), ("P", "H"), ("final", "P")):
        delta = [r["stats"][a]["ndcg10"] - r["stats"][b]["ndcg10"] for r in grouped["all"]]
        report["all"]["pairs"][a + "-" + b]["ndcg10"]["ci95"] = evaluate.interval(
            delta, [r["source"] for r in rows], reps=10000)
    ledger = []
    for name in NAMES:
        measures = report["all"]["methods"][name]
        ledger.append(dict(name=name, kind="primary" if name == CONFIG["primary"] else "control",
                           **{k: measures[k] for k in evaluate.METRICS},
                           tokens=measures["tokens"]["mean"], evidence="artifacts/rankings.jsonl.gz"))
    write_once(ART / "rankings.jsonl.gz", gzip.compress(bytes(evidence), mtime=0))
    write_once(ART / "ledger.json", pretty(ledger))
    write_once(ART / "diagnostics.json", pretty(report))
    print("Verified", len(rows), "rows. Official trial checked:", prior is not None)
    print("Uncompressed rankings SHA256", digest(evidence))
    print("Submission SHA256", bon.fingerprint(SUB))


if __name__ == "__main__":
    main()
