"""Verify repeated rankings and quantify paired exploratory differences."""
import argparse
import gzip
import json
from pathlib import Path
import sys

ROLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROLE.parents[3]))
from evaluate import interval


def records(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f]


def main(sweep, trial):
    root = ROLE / "artifacts"
    full = records(root / trial / "per_query.jsonl.gz")
    test = records(root / sweep / "w1.5-g1.jsonl.gz")
    ablation = records(root / sweep / "w1.5-g0.jsonl.gz")
    for r, t, a in zip(full, test, ablation, strict=True):
        assert r["qid"] == t["qid"] == a["qid"]
        assert r["candidate"] == t["metrics"] and r["ranking"] == t["ranking"]
    print("Matched", len(full))
    sources = [r["source"] for r in full]
    for label, control in (("cos10", [r["cos10"] for r in full]),
                           ("no_guard", [r["metrics"]["ndcg10"] for r in ablation])):
        delta = [r["candidate"]["ndcg10"]-v for r, v in zip(full, control, strict=True)]
        print(label, sum(delta)/len(delta), interval(delta, sources),
              sum(d > 0 for d in delta), sum(d < 0 for d in delta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep")
    parser.add_argument("trial")
    args = parser.parse_args()
    main(args.sweep, args.trial)
