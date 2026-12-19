"""Attribute differences in frozen outputs to positive availability and gate state."""
import gzip
import json
from statistics import mean
from pathlib import Path

from diagnose import score, save

ROOT = Path(__file__).resolve().parent


def stats(a, b, data, group):
    pairs = [(s[a], s[b]) for s in data]
    if not pairs:
        return None
    return dict(method=a, ref=b, group=group, n=len(data),
                ndcg=mean(score(x) for x, y in pairs),
                ref_ndcg=mean(score(y) for x, y in pairs),
                delta=mean(score(x)-score(y) for x, y in pairs),
                wins=sum(score(x)>score(y) for x, y in pairs),
                losses=sum(score(x)<score(y) for x, y in pairs),
                rescued=sum(x["rank"]>0 and not y["rank"] for x, y in pairs),
                lost=sum(y["rank"]>0 and not x["rank"] for x, y in pairs),
                doc_gain=sum(x["doc10"]>y["doc10"] for x, y in pairs),
                doc_loss=sum(x["doc10"]<y["doc10"] for x, y in pairs),
                head_change=sum(x["head"]!=y["head"] for x, y in pairs),
                first_gain=sum(x["rank"]==1 and y["rank"]!=1 for x, y in pairs),
                first_loss=sum(x["rank"]!=1 and y["rank"]==1 for x, y in pairs),
                tokens=mean(x["tokens"] for x, y in pairs),
                ref_tokens=mean(y["tokens"] for x, y in pairs))


def pathways(stage):
    with gzip.open(ROOT/"raw"/stage/"diagnostics.jsonl.gz","rt",encoding="utf8") as f:
        data = [json.loads(line)["scores"] for line in f]
    report = []
    for b in ("R+B","M+B","full+B","A4_noB"):
        partition = {(True,True):"both", (True,False):"A4_only", (False,True):"reference_only",
                     (False,False):"neither"}
        groups = {g:[] for g in partition.values()}
        for s in data:
            x, y = s["A4"], s[b]
            groups[partition[(x["paid_positive"],y["paid_positive"])]].append(s)
            if (x["rank"] and not x["paid_positive"]) or (y["rank"] and not y["paid_positive"]):
                raise ValueError("Positive retrieved outside request pool")
        report.extend(stats("A4",b,rows,g) for g,rows in groups.items())
    for active in (True,False):
        rows = [s for s in data if bool(s["A5"]["tokens"])==active]
        for s in rows:
            if s["A5"]!=s["M+B" if active else "raw_M+B"]:
                raise ValueError("Path mismatch")
        for a,b in (("M+B","raw_M+B"),("A5","independent"),("A5","gate_noB"),
                    ("A5","A4"),("A5","M+B")):
            report.append(stats(a,b,rows,"on" if active else "off"))
    save(stage+"-pathways.csv",[row for row in report if row])


if __name__=="__main__":
    for stage in ("explore","validation"):
        pathways(stage)
