"""r002 A6, deterministic score replay. No fitting or model inference."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import method as m

SEAT = Path(__file__).resolve().parents[1]
OUT = SEAT / "artifacts"
sys.path.insert(0, str(SEAT.parents[3]))
from bon import check_rules
from evaluate import encode, load_part, measure, pretty, summarize, write_once


def settings(x, requested, local):
    raw = x["raw"]
    f, fb = m.scores(x, local)
    base = m.top10(fb)
    equal = {c: raw[c] + local[c] for c in requested}
    limited = {c: f[c] + (fb[c] - f[c]) / 3 for c in requested}
    out = {"M": m.top10(f), "MB": base}
    for name, score, k in [
        ("raw1", raw, 1), ("F1", f, 1), ("F3", f, 3), ("F10", f, 10),
        ("equal1", equal, 1), ("equal3", equal, 3), ("limited10", limited, 10)
    ]:
        out[name] = m.promote(base, score, k)
    # A change of source must be endorsed by the local winner.
    leader = m.doc(out["F1"][0])
    supporters = {m.doc(out["raw1"][0]), m.doc(m.promote(base, local, 1)[0])}
    out["vote1"] = out["F1"] if leader in supporters else out["raw1"]
    return out


def compare(r, b):
    return dict(improved=int(r["ndcg10"] > b["ndcg10"]),
                worsened=int(r["ndcg10"] < b["ndcg10"]),
                protected=int(r["hit1"] > b["hit1"]),
                harmed=int(r["hit1"] < b["hit1"]),
                rescued=int(r["recall10"] > b["recall10"]),
                lost=int(r["recall10"] < b["recall10"]),
                doc_gain=int(r["doc_hit10"] > b["doc_hit10"]),
                doc_loss=int(r["doc_hit10"] < b["doc_hit10"]))


def totals(rows, ref):
    diffs = [compare(r, b) for r, b in zip(rows, ref, strict=True)]
    return {k: sum(d[k] for d in diffs) for k in diffs[0]}


def run():
    check_rules(SEAT.parents[1])
    rows = load_part("explore")
    assert len(rows) == 4396
    metrics = defaultdict(list)
    payloads = defaultdict(bytearray)
    for row in rows:
        x = row["x"]
        requested = m.plan(x)
        local = {c: row["local"][c] for c in requested}
        assert len(requested) == len(local)
        assert m.doc(row["gold"]) == row["source"]
        outputs = settings(x, requested, local)
        for name, ranking in outputs.items():
            assert len(ranking) == len(set(ranking)) == 10 and set(ranking) <= set(local)
            if name != "M":
                assert set(ranking) == set(outputs["MB"])
            docs = set(map(m.doc, ranking))
            rec = measure(row, ranking, requested)
            rec.update(doc_hit10=int(row["source"] in docs), distinct_docs=len(docs))
            metrics[name].append(rec)
            payloads[name].extend(encode(dict(qid=row["qid"], ranking=ranking,
                                              requested=requested, metrics=rec)))
    for name, values in metrics.items():
        result = summarize(values, metrics["MB"])
        result["p95"] = {k: float(np.percentile([r[k] for r in values], 95))
                         for k in ("targets", "windows", "tokens")}
        result["vs"] = {ref: totals(values, metrics[ref]) for ref in ("M", "MB")}
        dest = OUT / name
        write_once(dest / "metrics.json", pretty(result))
        write_once(dest / "per_query.jsonl.gz", gzip.compress(bytes(payloads[name]), mtime=0))
        print(name, *(round(result[k], 7) for k in
                      ("ndcg10", "recall10", "hit1", "doc_hit10", "distinct_docs")),
              result["vs"]["MB"])


if __name__ == "__main__":
    run()
