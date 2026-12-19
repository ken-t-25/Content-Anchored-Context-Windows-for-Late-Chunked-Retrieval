"""Offline exploration only. Run as a script from the repository root."""
from collections import defaultdict
import gzip
import json
from math import ceil
from pathlib import Path
import sys

import method

HERE = Path(__file__).resolve().parent
ART = HERE.parent / "artifacts"
ROUND = HERE.parents[2]
sys.path.insert(0, str(ROUND.parents[1]))
from bon import check_rules, fingerprint
from evaluate import interval, measure
from panel import digest, encode, load_part, pretty, require, write_once

CONTROLS = ("H", "D", "L")
NAMES = (*CONTROLS, *method.RULES)
METRICS = ("ndcg10", "recall10", "hit1", "tokens")


def predict_all(x, local):
    k = method.plan(x)
    doc = method.document
    require(len(k) == len(set(k)) and set(k) == set(local), "K mismatch")
    orders = {name: method.rerank(x, local, name) for name in NAMES}
    h = orders["H"]
    for name, full in orders.items():
        require(len(full) == len(k) and set(full) == set(k), "Incomplete " + name)
        require(list(map(doc, full)) == list(map(doc, h)), "Document drift " + name)
    require(orders["final"] == method.order(x, local), "Order differs")
    require(orders["final"][:10] == method.rank(x, local), "Rank differs")
    active = method.broad(x["text"])
    require(orders["final"] == (orders["P"] if active else h), "Gate mismatch")
    return {name: order[:10] for name, order in orders.items()}, active


def is_lead(chunk):
    """Evaluation only, after all rankings have been computed."""
    return int(chunk.rsplit("_", 1)[1]) == 0


def mean(values):
    return sum(values) / len(values)


def ledger_entry(records, name):
    kind = "control" if name in CONTROLS else ("primary" if name == "final" else "variant")
    return dict(name=name, kind=kind,
                **{m: mean([r["metrics"][name][m] for r in records]) for m in METRICS},
                evidence="artifacts/rankings.jsonl.gz")


def summarize(rows, name, ref, with_interval=False):
    diffs = [r["metrics"][name]["ndcg10"] - r["metrics"][ref]["ndcg10"] for r in rows]
    changes = defaultdict(int)
    for r in rows:
        new, old = r["ranks"][name], r["ranks"][ref]
        gold = r["gold"]
        first_gain = new[0] == gold != old[0]
        first_loss = old[0] == gold != new[0]
        raised = [c for i, c in enumerate(new) if is_lead(c) and c not in old[:i+1]]
        changes["changed_top10"] += new != old
        changes["in"] += gold in new and gold not in old
        changes["out"] += gold in old and gold not in new
        changes["first_gain"] += first_gain
        changes["first_loss"] += first_loss
        changes["changed_top1"] += new[0] != old[0]
        changes["new_lead_at1"] += new[0] != old[0] and is_lead(new[0])
        changes["wrong_new_lead_at1"] += new[0] != old[0] and is_lead(new[0]) and new[0] != gold
        changes["first_loss_to_lead"] += first_loss and is_lead(new[0])
        changes["any_wrong_lead_raised"] += any(c != gold for c in raised)
        changes["both_DL_wrong"] += r["both_wrong"]
        changes["both_DL_wrong_recovered"] += r["both_wrong"] and new[0] == gold
        changes["both_DL_wrong_extra"] += r["both_wrong"] and first_gain
        changes["both_DL_wrong_lost"] += r["both_wrong"] and first_loss
    record = dict(n=len(rows), delta=mean(diffs), wins=sum(d > 0 for d in diffs),
                  losses=sum(d < 0 for d in diffs), **changes)
    if with_interval:
        record["ci95"] = interval(diffs, [r["source"] for r in rows])
    return record


def examples(rows):
    """Keep only the first case of each type in private diagnostics."""
    cases = {}
    for i, row in enumerate(rows):
        g, ranks = row["gold"], row["ranks"]
        h, p, a = (ranks[name][0] for name in ("H", "P", "final"))
        tags = {
            "lead_gain": a == g != h and is_lead(g),
            "wrong_lead_loss": h == g != a and is_lead(a),
            "body_gain": a == g != h and not is_lead(g),
            "both_DL_wrong_gain": a == g != h and row["both_wrong"],
            "gate_saved_body": a == g != p and not is_lead(g),
            "gate_missed_lead": p == g != a and is_lead(g),
        }
        for tag, ok in tags.items():
            if ok and tag not in cases:
                cases[tag] = dict(index0=i, active=row["active"], lead=row["lead"],
                                  gold_rank={k: v.index(g)+1 if g in v else None
                                             for k, v in ranks.items()})
    return cases


def diagnostics(records):
    groups = {"all": records}
    for flag in ("active", "lead"):
        for value in (True, False):
            groups[f"{flag}_{value}"] = [r for r in records if r[flag] == value]
    for active in (True, False):
        for lead in (True, False):
            groups[f"active_{active}_lead_{lead}"] = [
                r for r in records if r["active"] == active and r["lead"] == lead
            ]
    comparisons = {}
    for name, ref in [*((n, "H") for n in NAMES if n != "H"), ("final", "P")]:
        chosen = groups if name in ("final", "P") else {"all": records}
        comparisons[f"{name}-{ref}"] = {
            label: summarize(group, name, ref, with_interval=name == "final" and label == "all")
            for label, group in chosen.items() if group
        }
    costs = {}
    for metric in ("targets", "windows", "tokens", "active"):
        values = sorted(r["metrics"]["final"][metric] for r in records)
        costs[metric] = dict(mean=mean(values), p95=values[ceil(.95 * len(values))-1],
                             maximum=max(values))
    return dict(submission=fingerprint(HERE), n=len(records), costs=costs,
                bootstrap=dict(unit="source", reps=10000, seed=0, metric="ndcg10"),
                comparisons=comparisons, examples=examples(records))


def verify_trial(records, ledger):
    trial = ART / "final"
    if not trial.exists():
        return
    report = json.loads((trial / "metrics.json").read_bytes())
    require(report["submission"] == fingerprint(HERE), "Different submission")
    final = next(row for row in ledger if row["name"] == "final")
    require(all(report["metrics"]["candidate"][m] == final[m] for m in METRICS), "Metrics differ")
    payload = gzip.decompress((trial / "per_query.jsonl.gz").read_bytes())
    require(digest(payload) == report["per_query_sha256"], "Trial digest mismatch")
    for raw, rec in zip(payload.splitlines(), records, strict=True):
        item = json.loads(raw)
        require(item["qid"] == rec["qid"] and item["ranking"] == rec["ranks"]["final"]
                and item["requested"] == rec["k"] and item["candidate"] == rec["metrics"]["final"],
                "Per-query discrepancy")
    print("Verified official trial against ledger and every query.")


def main():
    check_rules(ROUND)
    panel = load_part("explore")
    records = []
    for row in panel:
        x = row["x"]
        k = method.plan(x)
        ranks, active = predict_all(x, {c: row["local"][c] for c in k})
        metrics = {name: measure(row, ranked, k) for name, ranked in ranks.items()}
        gold = row["gold"]
        records.append(dict(qid=row["qid"], source=row["source"], gold=gold,
                            k=k, ranks=ranks, metrics=metrics, active=active, lead=is_lead(gold),
                            both_wrong=all(ranks[n][0] != gold for n in ("D", "L"))))
    ledger = [ledger_entry(records, n) for n in NAMES]
    payload = b"".join(encode(dict(qid=r["qid"], ranks=r["ranks"])) for r in records)
    write_once(ART / "rankings.jsonl.gz", gzip.compress(payload, mtime=0))
    write_once(ART / "ledger.json", pretty(ledger))
    write_once(ART / "protocol" / "diagnostics.json", pretty(diagnostics(records)))
    verify_trial(records, ledger)
    print(f"Checked {len(records)} queries and {len(ledger)} policies.")


if __name__ == "__main__":
    main()
