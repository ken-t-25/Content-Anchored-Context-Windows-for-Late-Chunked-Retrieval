"""Explore-only controls and branch audit for r004 A6. No fitting or search."""
import argparse
import gzip
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEAT = HERE.parent
ROUND = SEAT.parents[1]
OUT = SEAT / "artifacts"
sys.path.insert(0, str(ROUND.parents[1]))
from bon import check_rules, fingerprint
from evaluate import load_method, measure, predict, unique_ids
from panel import digest, encode, load_part, pretty, require, write_once

NAMES = ("H", "K100", "closed", "G", "final")
QUALITY = ("ndcg10", "recall10", "hit1")
COSTS = ("targets", "windows", "tokens")


def control_plan(x):
    """Independent transcription of the four fixed reference policies."""
    seeds, raw = x["seeds"], x["raw"]
    gate = raw[seeds[0]] - raw[seeds[1]] <= .025
    docs = {c: c.rpartition("_")[0] for c in raw}
    groups = {}
    for seed in seeds:
        groups.setdefault(docs[seed], []).append(seed)
    t = raw[seeds[-1]]
    gain = {d: max(0., max(raw[c] for c in v) - t) for d, v in groups.items()}
    lead = {d: .06 if v[0] == x["near"][v[0]][0] else 0. for d, v in groups.items()}
    neighbors = [c for c in raw if c not in seeds]
    k = seeds + sorted(neighbors, key=lambda c: -(raw[c] + gain[docs[c]]))[:4]
    closed_pool = [c for c in raw if c in seeds or raw[c] >= t - .03]
    closed = sorted(closed_pool, key=lambda c: -(3*raw[c] + 3*gain[docs[c]]))[:10]
    plans = {"H": k, "K100": k, "closed": [], "G": k if gate else []}

    def rankings(local_k):
        # Only the fully active controls need K when the gate is closed.
        pool = [c for c in raw if c in k]
        f = {c: 2*raw[c] + local_k[c] for c in pool}
        h = sorted(pool, key=lambda c: -(f[c] + (3*gain[docs[c]] + lead[docs[c]])))[:10]
        base = sorted(pool, key=lambda c: -(f[c] + 3*gain[docs[c]]))[:10]
        return {"H": h, "K100": base, "closed": closed, "G": base if gate else closed}

    return gate, plans, rankings


def score(row, method):
    x = row["x"]
    ranked, used = predict(method, row)
    gate, plans, controls = control_plan(x)
    ranks = controls({c: row["local"][c] for c in plans["H"]})
    require(list(used) == plans["G"], "Plan diverged from G")
    require(ranked == ranks["H" if gate else "G"], "Branch mismatch")
    plans["final"], ranks["final"] = list(used), ranked
    stats = {}
    for name in NAMES:
        unique_ids(plans[name], set(x["raw"]), "control plan")
        unique_ids(ranks[name], set(x["raw"]), "top ten")
        require(len(ranks[name]) == 10, "Incomplete ranking")
        stats[name] = measure(row, ranks[name], plans[name])
    require(all(stats["G"][key] == stats["final"][key] for key in COSTS), "Cost mismatch")
    return "open" if gate else "closed", ranks, stats, list(used)


def summary(data):
    n = len(data)
    out = {key: sum(r[key] for r in data) / n for key in (*QUALITY, *COSTS, "active")}
    for key in COSTS:
        values = sorted(r[key] for r in data)
        out[key + "_p95"] = values[math.ceil(.95*n) - 1]
        out[key + "_peak"] = values[-1]
    return out


def paired(ranks, base, new):
    # Zero means the sole positive chunk is absent from the top ten.
    transitions = Counter((r[base], r[new]) for r in ranks)
    tests = {
        "won": lambda a, b: 0 < b and (a == 0 or b < a),
        "lost": lambda a, b: 0 < a and (b == 0 or b > a),
        "first_in": lambda a, b: a != 1 and b == 1,
        "first_out": lambda a, b: a == 1 and b != 1,
        "top10_in": lambda a, b: a == 0 and b > 0,
        "top10_out": lambda a, b: a > 0 and b == 0,
    }
    counts = {key: sum(n for (a, b), n in transitions.items() if ok(a, b))
              for key, ok in tests.items()}
    counts["changed_positions"] = {f"{a}->{b}": n for (a,b), n in transitions.most_common()
                                   if a != b}
    return counts


def audit_group(records):
    table = {name: summary([stats[name] for stats, _ in records]) for name in NAMES}
    ranks = [r for _, r in records]
    pairs = [(base, "final") for base in NAMES[:-1]] + [("K100", "H")]
    changes = {f"{new}-{base}": paired(ranks, base, new) for base, new in pairs}
    return dict(n=len(records), methods=table, differences=changes)


def verify_trial(predictions, ledger):
    path = OUT / "final"
    report = json.loads((path / "metrics.json").read_bytes())
    require(report["submission"] == fingerprint(HERE), "Trial used another submission")
    require(report["stage"] == "explore", "Unexpected trial stage")
    raw = gzip.decompress((path / "per_query.jsonl.gz").read_bytes())
    require(digest(raw) == report["per_query_sha256"], "Trial digest mismatch")
    for recorded, expected in zip(raw.splitlines(), predictions, strict=True):
        got = json.loads(recorded)
        require(all(got[key] == value for key, value in expected.items()), "Trial row mismatch")
    primary = next(entry for entry in ledger if entry["kind"] == "primary")
    require(all(primary[k] == report["metrics"]["candidate"][k] for k in (*QUALITY, "tokens")),
            "Official metrics mismatch")


def main(check):
    check_rules(ROUND)
    cfg = json.loads((HERE / "config.json").read_bytes())
    require([*cfg["controls"], cfg["primary"]] == list(NAMES), "Wrong policies")
    method = load_method(HERE)
    rows = load_part("explore")
    groups = {"all": [], "open": [], "closed": []}
    lines, predictions = [], []
    for row in rows:
        branch, ranks, stats, used = score(row, method)
        lines.append(encode(dict(qid=row["qid"], ranks=ranks)))
        predictions.append(dict(qid=row["qid"], source=row["source"], requested=used,
                                ranking=ranks["final"], candidate=stats["final"]))
        positions = {name: seq.index(row["gold"])+1 if row["gold"] in seq else 0
                     for name, seq in ranks.items()}
        for key in ("all", branch):
            groups[key].append((stats, positions))

    audit = {key: audit_group(group) for key, group in groups.items()}
    table = audit["all"]["methods"]
    ledger = [dict(name=name, kind="primary" if name == "final" else "control",
                   **{k: table[name][k] for k in (*QUALITY, "tokens")},
                   evidence="artifacts/rankings.jsonl.gz") for name in NAMES]
    files = {"rankings.jsonl.gz": gzip.compress(b"".join(lines), mtime=0),
             "ledger.json": pretty(ledger), "diagnostics.json": pretty(audit)}
    if check:
        for name, data in files.items():
            require((OUT / name).read_bytes() == data, f"Replay mismatch in {name}")
        verify_trial(predictions, ledger)
        print(f"Confirmed trial, plans, metrics and branch rankings for {len(rows)} queries")
    else:
        for name, data in files.items():
            write_once(OUT / name, data)
        print(pretty(ledger).decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare to saved replay and final trial")
    main(parser.parse_args().check)
