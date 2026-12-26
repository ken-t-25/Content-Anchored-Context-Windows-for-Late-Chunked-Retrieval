"""Verify the official explore output against the complete ledger and earlier runs."""
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

import method

SEAT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SEAT.parents[3]))
from bon import fingerprint
from evaluate import measure
from panel import digest, load_part


def expected_orders(x, local):
    seeds, d = x["seeds"], x["raw"]
    doc = lambda c: c.rsplit("_", 1)[0]
    by_doc = defaultdict(list)
    for s in seeds:
        by_doc[doc(s)].append(s)
    g = {a: max(0, max(d[c] for c in cs) - d[seeds[9]]) for a, cs in by_doc.items()}
    bonus = {}
    for a, cs in by_doc.items():
        start = x["near"][cs[0]][0] == cs[0]
        bonus[a] = 3 * g[a] + (0.06 if start else 0)
    k = seeds + sorted((c for c in d if c not in seeds), key=lambda c: -d[c]-g[doc(c)])[:4]
    h = sorted((c for c in d if c in k), key=lambda c: -(2*d[c]+local[c]+bonus[doc(c)]))
    return k, h


def verify():
    p = SEAT / "artifacts"
    stats = json.loads((p / "final/metrics.json").read_bytes())
    assert stats["submission"] == fingerprint(SEAT / "submission")
    payload = gzip.decompress((p / "final/per_query.jsonl.gz").read_bytes())
    assert digest(payload) == stats["per_query_sha256"]
    ledger = json.loads((p / "ledger.json").read_bytes())
    names = {t["name"] for t in ledger}
    assert len(names) == len(ledger) == 11
    totals = defaultdict(Counter)
    cases = load_part("explore")
    files = [gzip.decompress((p / run / "rankings.jsonl.gz").read_bytes()).splitlines()
             for run in ("controls", "six", "")]
    for row, raw, ctrl, six, last in zip(cases, payload.splitlines(), *files, strict=True):
        official, a, b, c = map(json.loads, (raw, ctrl, six, last))
        assert row["qid"] == official["qid"] == a["qid"] == b["qid"] == c["qid"]
        ranks = c["ranks"]
        assert set(ranks) == names
        for earlier in (a, b):
            assert all(ranks[m] == r for m, r in earlier["ranks"].items())
        x = row["x"]
        k = official["requested"]
        local = {j: row["local"][j] for j in k}
        expected_k, h = expected_orders(x, local)
        assert k == expected_k and ranks["H"] == h[:10]
        order = method.order(x, local)
        assert sorted(order) == sorted(k)
        assert list(map(method.doc, order)) == list(map(method.doc, h))
        assert order[:10] == ranks["final"] == official["ranking"]
        for name, top in ranks.items():
            assert len(set(top)) == len(top) == 10 and set(top) <= set(k)
            assert list(map(method.doc, top)) == list(map(method.doc, h[:10]))
            totals[name].update(measure(row, top, k))
    for item in ledger:
        for field in ("ndcg10", "recall10", "hit1", "tokens"):
            assert item[field] == totals[item["name"]][field] / len(cases)
    print(len(cases), "explore records verified across", len(ledger), "entries")
    print("submission", stats["submission"])
    print("per_query_sha256", stats["per_query_sha256"])
    print("rankings_sha256", digest((p / "rankings.jsonl.gz").read_bytes()))


if __name__ == "__main__":
    verify()

