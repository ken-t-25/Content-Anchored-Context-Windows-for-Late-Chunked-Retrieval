"""Audit gate-off access, paired shortlists, and diversity on the two authorized partitions."""
from math import ceil
from statistics import mean
import gzip
import json

from recheck import HERE, RD, bon, require, emit
from panel import load_part
from analysis import candidates
from pools import pool
from pathways import stats


def bill(tag, lengths, costs):
    def tail(seq):
        return sorted(seq)[ceil(.95 * len(seq))-1]
    return dict(group=tag, n=len(costs), extra_raw=mean(lengths), p95_extra_raw=tail(lengths),
                mean_tokens=mean(costs), p95_tokens=tail(costs), max_tokens=max(costs))


def audit_costs(stage):
    rows = load_part(stage)
    entries = candidates(stage)
    with gzip.open(HERE/"raw"/stage/"diagnostics.jsonl.gz","rt",encoding="utf8") as file:
        records = [json.loads(line) for line in file]
    sizes, costs, active = [], [], []
    counts = {}
    for row,info,a4,a5 in zip(rows,records,entries["A4"],entries["A5"],strict=True):
        require(row["qid"]==info["qid"]==a4["qid"]==a5["qid"], "Unpaired inputs")
        x = row["x"]
        extra = len(x["raw"])-len(x["seeds"])
        flag = x["raw"][x["seeds"][0]]-x["raw"][x["seeds"][1]]<=.025
        require(flag==bool(a5["requested"])==bool(a5["candidate"]["tokens"]), "Invalid gate request")
        sizes.append(extra)
        costs.append(a5["candidate"]["tokens"])
        active.append(flag)
        scores = info["scores"]
        for label,key in (("R+B","R"),("M+B","M"),("full+B","full"),("C3+B","C3")):
            ref = set(pool(x,key))
            paid = set(a4["requested"])
            if key=="R":
                require(len(ref)==len(paid),"Different target budget")
            bag = counts.setdefault(label,dict(reference=label, n=len(rows), different_pools=0,
                head_changed=0, doc_gain=0, doc_loss=0, less_diverse=0, more_diverse=0,
                charged_less=0, charged_more=0, added_positive=0, dropped_positive=0))
            c,d = scores["A4"],scores[label]
            changed = {"different_pools": paid!=ref, "head_changed": c["head"]!=d["head"],
                       "doc_gain": c["doc10"]>d["doc10"], "doc_loss": c["doc10"]<d["doc10"],
                       "less_diverse": c["docs"]<d["docs"],"more_diverse": c["docs"]>d["docs"],
                       "charged_less":c["tokens"]<d["tokens"],"charged_more":c["tokens"]>d["tokens"],
                       "added_positive": row["gold"] in paid-ref,"dropped_positive":row["gold"] in ref-paid}
            for k,v in changed.items():
                bag[k] += int(v)
    groups = []
    for flag,name in ((None,"all"),(True,"on"),(False,"off")):
        selected = [i for i,a in enumerate(active) if flag in (None,a)]
        groups.append(bill(name,[sizes[i] for i in selected],[costs[i] for i in selected]))
    emit(HERE/(stage+"-gate-cost.csv"),groups)
    emit(HERE/(stage+"-shortlist.csv"),list(counts.values()))
    segments = []
    for key,criterion in (("all",lambda q:True),("span_lt_06",lambda q:q["span"]<.06),
                          ("span_ge_06",lambda q:q["span"]>=.06),
                          ("leading_doc_correct",lambda q:q["source_leads"]),
                          ("leading_doc_wrong",lambda q:not q["source_leads"])):
        group = [q["scores"] for q in records if criterion(q)]
        for a,b in (("A4","C3+B"),("A4","A4_noB"),("A4","independent"),("A5","gate_noB")):
            segments.append(stats(a,b,group,key))
    emit(HERE/(stage+"-segments.csv"),segments)


if __name__=="__main__":
    bon.main_only()
    bon.check_rules(RD)
    for part in ("explore","validation"):
        audit_costs(part)
