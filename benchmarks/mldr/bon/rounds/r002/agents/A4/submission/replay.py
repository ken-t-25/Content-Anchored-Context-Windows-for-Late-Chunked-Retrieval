"""Replay seven predefined routing policies and controls over distributed explore only."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROLE.parents[3]))
import bon
from evaluate import encode, load_part, measure, pretty, reference, summarize, write_once

# (document gap weight, adjacent seed gap weight, cap on combined boost)
ROUTES = {
    "doc25": (.25, 0., None),
    "doc50": (.50, 0., None),
    "doc100": (1., 0., None),
    "near25": (0., .25, None),
    "near50": (0., .50, None),
    "mix": (.25, .25, None),
    "cap": (.50, 0., .02),
}
POOLS = ["R", "M", "cos3", "full", *ROUTES]
CONTROLS = ["independent", "rrf3", "R", "M", "cos3", "full"]
ART = ROLE / "artifacts"


def doc(c):
    return c.rsplit("_", 1)[0]


def selections(x):
    seeds, raw = x["seeds"], x["raw"]
    t = raw[seeds[-1]]
    dgap, agap = {}, {}
    for s in seeds:
        dgap[doc(s)] = max(dgap.get(doc(s), 0), raw[s] - t)
        for c in x["near"][s]:
            assert doc(s) == doc(c)
            agap[c] = max(agap.get(c, 0), raw[s] - t)
    assert set(agap) == set(raw)
    rest = [c for c in raw if c not in seeds]
    pools = {
        "R": seeds + sorted(rest, key=raw.get, reverse=True)[:4],
        "M": seeds + [c for c in rest if raw[c] >= t - .03],
        "cos3": seeds + [c for c in rest if any(c in x["near"][s] for s in seeds[:3])],
        "full": list(raw),
    }
    for name, (wd, wa, cap) in ROUTES.items():
        def priority(c):
            boost = wd * dgap[doc(c)] + wa * agap[c]
            return raw[c] + (min(boost, cap) if cap is not None else boost)
        pools[name] = seeds + sorted(rest, key=priority, reverse=True)[:4]
        assert len(pools[name]) == len(pools["R"]) == len(set(pools[name]))
    return pools, dgap


def runs(row):
    x = row["x"]
    raw = x["raw"]
    pools, dgap = selections(x)
    for name in ("independent", "rrf3"):
        yield name, *reference(name, x, row["local"])
    for name, used in pools.items():
        local = {c: row["local"][c] for c in used}
        present = [c for c in raw if c in local]
        for w, suffix in [(3, "_B"), (0, "_F")]:
            top = sorted(present, key=lambda c: 2*raw[c]+local[c]+w*dgap[doc(c)], reverse=True)[:10]
            assert len(set(top)) == 10 and set(top) <= set(local)
            yield name + suffix, top, used


def pilot():
    bon.check_rules(ROLE.parents[1])
    rows = load_part("explore")
    assert len(rows) == len({r["source"] for r in rows}) == 4396
    stats, evidence = {}, {}
    for row in rows:
        gold = row["gold"]
        assert doc(gold) == row["source"]
        for name, ranked, used in runs(row):
            sources = set(map(doc, ranked))
            metrics = measure(row, ranked, used)
            metrics.update(doc_hit=int(row["source"] in sources), docs=len(sources),
                           missed_gold=int(gold in row["x"]["raw"] and gold not in used),
                           selected_gold=int(gold in used), available_gold=int(gold in row["x"]["raw"]))
            stats.setdefault(name, []).append(metrics)
            evidence.setdefault(name, bytearray()).extend(encode(dict(qid=row["qid"],
                ranking=ranked, requested=used, **metrics)))
    for name, values in stats.items():
        result = summarize(values, stats["independent"])
        for k in ("targets", "windows", "tokens"):
            result[k+"_p95"] = float(np.quantile([r[k] for r in values], .95))
        result["missed_n"] = sum(r["missed_gold"] for r in values)
        if name == "independent":
            result["missed_n"] = None  # no context requested
        print(name, " ".join(f"{result[k]:.6f}" for k in
              ("ndcg10","recall10","hit1","tokens","doc_hit","docs")), result["missed_n"])
        out = ART / name
        write_once(out/"per_query.jsonl.gz", gzip.compress(bytes(evidence[name]), compresslevel=3, mtime=0))
        write_once(out/"metrics.json", pretty(result))


if __name__ == "__main__":
    pilot()
