"""A3 offline diagnostics. Run from repo root with a fresh experiment name."""
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

SEAT = Path(__file__).resolve().parents[1]
BON = SEAT.parents[3]
sys.path.insert(0, str(BON))
import bon
from evaluate import load_part, reference, measure, summarize


def signals(x):
    raw = x["raw"]
    s = x["seeds"]
    first, second, third, last = (raw[c] for c in (s[0], s[1], s[2], s[9]))
    d2, d3, d10 = first-second, first-third, first-last
    blend = (d2 + d10) / 2
    return d2, dict(
        b20=blend < .02, b30=blend < .03, b40=blend < .04, b50=blend < .05,
        t30=d3 < .03, t40=d3 < .04, w40=d10 < .04, w60=d10 < .06,
        c88=first < .88, c90=first < .90,
        any20=d2 < .02 or d10 < .04, any30=d2 < .03 or d10 < .05,
    )


def describe(z):
    return dict(mean=float(np.mean(z)), p95=float(np.quantile(z, .95)),
                p99=float(np.quantile(z, .99)), maximum=int(np.max(z)))


def evaluate_gate(mask, off, on, delta):
    picked = [on[i] if v else off[i] for i, v in enumerate(mask)]
    record = summarize(picked, off)
    record["tails"] = {key:describe([r[key] for r in picked]) for key in ("windows", "tokens")}
    for state, sub in (("on", mask), ("off", ~mask)):
        ids = np.flatnonzero(sub)
        if not len(ids):
            continue
        d = delta[ids]
        record[state] = dict(n=len(ids), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                            ties=int((d == 0).sum()), mean_delta=float(d.mean()),
                            rescues=sum(on[i]["recall10"] > off[i]["recall10"] for i in ids),
                            evictions=sum(on[i]["recall10"] < off[i]["recall10"] for i in ids),
                            windows_if_active=describe([on[i]["windows"] for i in ids]))
    return record


def main(tag):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,31}", tag):
        raise ValueError("Use a new short experiment ID")
    bon.check_rules(SEAT.parents[1])
    target = SEAT / "artifacts" / tag
    target.mkdir(exist_ok=False)
    rows = load_part("explore")
    sign = [signals(r["x"]) for r in rows]
    order = np.argsort([v[0] for v in sign], kind="stable")
    masks = {name:np.asarray([v[1][name] for v in sign]) for name in sign[0][1]}
    for name, mask in list(masks.items()):
        control = np.zeros(len(rows), dtype=bool)
        control[order[:mask.sum()]] = True
        masks["gap_" + name] = control
    masks["never"] = np.zeros(len(rows), dtype=bool)
    masks["always"] = np.ones(len(rows), dtype=bool)
    off, on = [], []
    with gzip.open(target / "diagnostics.jsonl.gz", "wt", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            x = row["x"]
            old, new = [], []
            for name, result, ranking in (("independent", off, old), ("cos3", on, new)):
                ids, requested = reference(name, x, row["local"])
                ranking.extend(ids)
                result.append(measure(row, ids, requested))
            before, after = [ids.index(row["gold"])+1 if row["gold"] in ids else None
                             for ids in (old,new)]
            detail = dict(i=i, qid=row["qid"], before=before, after=after,
                          gap2=sign[i][0], gap10=x["raw"][old[0]]-x["raw"][old[9]],
                          delta=on[i]["ndcg10"]-off[i]["ndcg10"],
                          windows=on[i]["windows"], tokens=on[i]["tokens"],
                          enabled=[name for name, mask in masks.items() if mask[i]])
            f.write(json.dumps(detail) + "\n")
    delta = np.array([a["ndcg10"] - b["ndcg10"] for a,b in zip(on,off,strict=True)])
    stats = {name:evaluate_gate(mask,off,on,delta) for name,mask in masks.items()}
    for name, record in stats.items():
        print(name, *(round(record[k],6) for k in ("active","ndcg10","recall10","hit1","windows")),
              record["rescued"],record["lost"], flush=True)
    (target / "metrics.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
