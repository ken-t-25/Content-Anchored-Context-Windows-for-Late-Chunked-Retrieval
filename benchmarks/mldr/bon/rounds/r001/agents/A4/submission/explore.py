"""Offline explore-only diagnostics. No imports from this script in method.py."""
import gzip
import json
from pathlib import Path
import re
import sys

import method

SEAT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SEAT.parents[3]))
from bon import check_rules
from evaluate import reference, measure, summarize, interval
from panel import load_part, encode, pretty, digest, LOCK, write_once

# Fixed before the first aggregate exploration.
CONFIGS = {
    "control": (0, 0, 0, 0),
    "v01": (0.35, 0, 0, 0),
    "v02": (1, 0, 0, 0),
    "v03": (0, 0.35, 0, 0),
    "v04": (0, -0.35, 0, 0),
    "v05": (0, 0, 0.2, 0.2),
    "v06": (0, 0, -0.2, -0.2),
    "v07": (0, 0, 0.2, 0),
    "v08": (0, 0, 0, 0.2),
    "v09": (0.5, 0, 0.15, 0.15),
    "v10": (0.5, 0.25, 0, 0),
}


def comparison(records):
    d = [v["metrics"]["ndcg10"] - v["control"]["ndcg10"] for v in records]
    return dict(n=len(d), delta=sum(d) / len(d), wins=sum(u > 0 for u in d),
                losses=sum(u < 0 for u in d),
                rescued=sum(v["metrics"]["recall10"] > v["control"]["recall10"]
                            for v in records),
                lost=sum(v["metrics"]["recall10"] < v["control"]["recall10"]
                         for v in records))


def explore(label):
    check_rules(SEAT.parents[1])
    rows = load_part("explore")
    records = {name: [] for name in CONFIGS}
    for row in rows:
        x = row["x"]
        control, used = reference("cos10", x, row["local"])
        assert method.plan(x) == used
        features = method.evidence(x, {c: row["local"][c] for c in used})
        assert method.order(features, CONFIGS["control"]) == control
        baseline = measure(row, control, used)
        overlap = sum(map(len, x["near"].values())) - len(used)
        for name, weights in CONFIGS.items():
            result = method.order(features, weights)
            assert len(result) == len(set(result)) == 10
            records[name].append(dict(qid=row["qid"], overlap=overlap,
                                      ranking=result, control=baseline,
                                      metrics=measure(row, result, used)))
    for name, items in records.items():
        out = SEAT / "artifacts" / (label + "-" + name)
        payload = b"".join(encode(v) for v in items)
        by_overlap = {}
        for lo, hi in [(0, 0), (1, 3), (4, 30)]:
            group = [v for v in items if lo <= v["overlap"] <= hi]
            if group:
                by_overlap[f"{lo}-{hi}"] = comparison(group)
        stats = summarize([v["metrics"] for v in items], [v["control"] for v in items])
        data = dict(weights=CONFIGS[name], metrics_vs_cos10=stats,
                    paired=comparison(items), by_overlap=by_overlap,
                    split=digest(LOCK.read_bytes()), per_query_sha256=digest(payload))
        if CONFIGS[name] == method.WEIGHTS and label != "scan":
            data["ci95_vs_cos10"] = interval(
                [v["metrics"]["ndcg10"] - v["control"]["ndcg10"] for v in items],
                [r["source"] for r in rows])
        write_once(out / "per_query.jsonl.gz", gzip.compress(payload, compresslevel=3, mtime=0))
        write_once(out / "metrics.json", pretty(data))
        print(name, *(round(stats[k], 6) for k in ("ndcg10", "recall10", "hit1")),
              data["paired"], flush=True)


if __name__ == "__main__":
    label = sys.argv[1]
    if not re.fullmatch("[a-z0-9_-]{1,16}", label):
        raise ValueError("Expected a new alphanumeric trial prefix")
    explore(label)
