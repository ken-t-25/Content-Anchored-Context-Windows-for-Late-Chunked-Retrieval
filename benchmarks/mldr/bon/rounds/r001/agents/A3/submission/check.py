"""Reconcile an A3 trial with the exploratory gate and equal-rate control."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np


def records(folder, name):
    with gzip.open(folder / name, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def main(experiment, trial, gate):
    root = Path(__file__).resolve().parents[1] / "artifacts"
    diag = records(root / experiment, "diagnostics.jsonl.gz")
    run = records(root / trial, "per_query.jsonl.gz")
    stats = json.loads((root / experiment / "metrics.json").read_bytes())
    for key in (gate, "gap_" + gate, "always", "never"):
        print(key, json.dumps(stats[key]))
    control_diff = []
    examples = {}
    for d, row in zip(diag, run, strict=True):
        on = gate in d["enabled"]
        rival = "gap_" + gate in d["enabled"]
        assert d["qid"] == row["qid"]
        assert bool(row["requested"]) == on
        assert row["candidate"]["ndcg10"] == row["cos3" if on else "independent"]
        assert row["candidate"]["windows"] == on * d["windows"]
        assert row["candidate"]["tokens"] == on * d["tokens"]
        control_diff.append((on - rival) * d["delta"])
        if d["delta"]:
            group = (on, d["delta"] > 0, d["before"] is None, d["after"] is None)
            if group not in examples:
                examples[group] = [d[k] for k in ("i","gap2","gap10","before","after","delta","windows")]
    print("cases", examples)
    d = np.array(control_diff)
    print("matched difference, wins, losses", d.mean(), (d>0).sum(), (d<0).sum())


if __name__ == "__main__":
    main(*sys.argv[1:])
