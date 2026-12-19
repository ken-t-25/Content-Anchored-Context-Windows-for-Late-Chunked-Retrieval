"""Paired final comparison and anonymous examples against the scan control."""
from pathlib import Path
import gzip
import json
import re
import sys

SEAT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SEAT.parents[3]))
from evaluate import interval, reference
from panel import load_part, pretty, write_once, digest


def read(path):
    payload = gzip.decompress((path / "per_query.jsonl.gz").read_bytes())
    assert digest(payload) == json.loads((path / "metrics.json").read_bytes())["per_query_sha256"]
    return [json.loads(line) for line in payload.splitlines()]


def diagnose(prefix, final, label):
    art = SEAT / "artifacts"
    scan = read(art / (prefix + "-v02"))
    result = read(art / final)
    rows = load_part("explore")
    differences, wins, losses, gains, drops = [], [], [], [], []
    reranks = []
    for i, (a, b, row) in enumerate(zip(scan, result, rows, strict=True), 1):
        x = row["x"]
        gold = row["gold"]
        old, req = reference("cos10", x, row["local"])
        new = b["ranking"]
        assert a["qid"] == b["qid"] == row["qid"]
        assert a["ranking"] == new and b["requested"] == req
        assert a["metrics"] == b["candidate"] and b["cos10"] == a["control"]["ndcg10"]
        diff = b["candidate"]["ndcg10"] - b["cos10"]
        differences.append(diff)
        if diff:
            change = dict(line=i, overlap=a["overlap"], delta=diff,
                          previous=old.index(gold)+1 if gold in old else None,
                          final=new.index(gold)+1 if gold in new else None,
                          doc_seed_ranks=[j for j, c in enumerate(x["seeds"], 1)
                                          if c.rsplit("_", 1)[0] == gold.rsplit("_", 1)[0]])
            if gold not in old:
                gains.append(change)
            elif gold not in new:
                drops.append(change)
            else:
                reranks.append(diff)
                (wins if diff > 0 else losses).append(change)
    report = dict(n=len(rows), paired_bootstrap_source_seed0_10000=interval(
        differences, [r["source"] for r in rows]), rank_only=sum(reranks) / len(rows),
        recall_changes=(sum(differences) - sum(reranks)) / len(rows),
        examples=dict(rescue=gains[0], lost=drops[0], improved=wins[0], worsened=losses[0]))
    write_once(art / label / "paired.json", pretty(report))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    assert len(sys.argv) == 4 and all(re.fullmatch("[a-z0-9_-]{1,24}", s) for s in sys.argv[1:])
    diagnose(*sys.argv[1:])
