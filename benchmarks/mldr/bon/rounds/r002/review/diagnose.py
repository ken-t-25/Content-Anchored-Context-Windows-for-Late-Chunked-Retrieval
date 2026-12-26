"""Source coverage, positive reachability and disjoint failure counts on saved records."""
import csv
import gzip
import io
import json
from pathlib import Path
from math import log2

ROOT = Path(__file__).resolve().parent


def save(filename, records):
    text = io.StringIO()
    w = csv.DictWriter(text, fieldnames=records[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    payload = text.getvalue().encode()
    path = ROOT/filename
    if path.exists():
        if path.read_bytes()!=payload:
            raise ValueError("Different diagnostics")
    else:
        with path.open("xb") as stream:
            stream.write(payload)


def score(m):
    return 1/log2(m["rank"]+1) if m["rank"] else 0.


def summary(stage):
    path = ROOT/"raw"/stage/"diagnostics.jsonl.gz"
    with gzip.open(path,"rt",encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    pairs = [("M+B","M"),("full+B","full"),("R+B","R"),("C3+B","C3"),
             ("A2","M+B"),("A3","M+B"),("A4","R+B"),("A5","M+B"),
             ("A6","M+B"),("A4","M+B"),("A4","full+B"),("M+B","full+B")]
    results = []
    for key, cond in (("all",lambda r:True),("span_lt_06",lambda r:r["span"]<.06),
                      ("span_ge_06",lambda r:r["span"]>=.06),
                      ("leading_doc_correct",lambda r:r["source_leads"]),
                      ("leading_doc_wrong",lambda r:not r["source_leads"])):
        group = [r["scores"] for r in rows if cond(r)]
        if not group:
            continue
        for a,b in pairs:
            p = [(r[a],r[b]) for r in group]
            n = len(p)
            results.append(dict(group=key,method=a,ref=b,n=n,
                   delta=sum(score(l)-score(r) for l,r in p)/n,
                   changed_head=sum(l["head"]!=r["head"] for l,r in p),
                   first_gain=sum(l["rank"]==1 and r["rank"]!=1 for l,r in p),
                   first_loss=sum(l["rank"]!=1 and r["rank"]==1 for l,r in p),
                   doc_gain=sum(l["doc10"]>r["doc10"] for l,r in p),
                   doc_loss=sum(l["doc10"]<r["doc10"] for l,r in p),
                   rescued=sum(l["rank"]>0 and not r["rank"] for l,r in p),
                   lost=sum(r["rank"]>0 and not l["rank"] for l,r in p),
                   delta_docs=sum(l["docs"]-r["docs"] for l,r in p)/n))
    save(stage+"-groups.csv",results)
    recall = []
    for a in ("M+B","R+B","C3+B","A2","A3","A4","A6"):
        scores = [r["scores"] for r in rows]
        gains = [s for s in scores if s["full+B"]["rank"] and not s["full"]["rank"]]
        uncovered = [s for s in scores if not s["full"]["paid_positive"]]
        pruned = [s for s in scores if s["full"]["paid_positive"] and not s[a]["paid_positive"]]
        missed = [s for s in scores if s[a]["paid_positive"] and not s[a]["rank"]]
        if len(uncovered)+len(pruned)+len(missed) != sum(s[a]["rank"]==0 for s in scores):
            raise ValueError("Invalid miss decomposition")
        recall.append(dict(method=a,n=len(scores),outside_full=len(uncovered),
                      filtered=len(pruned),paid_but_missed=len(missed),full_bonus_rescues=len(gains),
                      excluded_rescues=sum(not s[a]["paid_positive"] for s in gains),
                      missed_rescues=sum(not s[a]["rank"] for s in gains)))
    save(stage+"-misses.csv",recall)


if __name__=="__main__":
    for split in ("explore","validation"):
        summary(split)
