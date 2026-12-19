"""Extract descriptive paired evidence for the predefined A6 intervention."""
import gzip
import json
import re
import sys
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
SEAT = HERE.parent
sys.path.insert(0, str(SEAT.parents[3]))
from evaluate import interval
from panel import load_part, pretty, write_once


def diagnose(final, sweep, tag):
    assert all(re.fullmatch(r"[a-z0-9_-]+", s) for s in (final, sweep, tag))
    base = SEAT / "artifacts"
    records = [json.loads(s) for s in gzip.open(base / final / "per_query.jsonl.gz")]
    prior = [json.loads(s) for s in gzip.open(base / sweep / "per_query.jsonl.gz")]
    deltas, ids, examples = [], [], {}
    changes = Counter()
    for record, diag, row in zip(records, prior, load_part("explore"), strict=True):
        for key in ("qid", "source"):
            assert row[key] == record[key] == diag[key]
        a, b = diag["ranks"]["length_10"], diag["ranks"]["cos3"]
        rank = record["ranking"]
        assert a == (rank.index(row["gold"]) + 1 if row["gold"] in rank else 0)
        deltas.append(record["candidate"]["ndcg10"] - record["cos3"])
        ids.append(row["source"])
        if a == b:
            continue
        mode = ("rescue" if b == 0 else "lost" if a == 0 else "new_first" if a == 1
                else "lost_first" if b == 1 else "up" if a < b else "down")
        changes[mode] += 1
        examples.setdefault(mode, dict(qid=row["qid"], cos3=b, candidate=a,
                                       tokens=row["x"]["tokens"][row["gold"]]))
    report = dict(changes=dict(changes), examples=examples, reps=10000, seed=0,
                  ci95_vs_cos3=interval(deltas, ids))
    write_once(base / tag / "metrics.json", pretty(report))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    diagnose(*sys.argv[1:])
