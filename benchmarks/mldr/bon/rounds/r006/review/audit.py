"""Audit frozen replay records. No candidate callbacks or new retrieval."""
from importlib.util import module_from_spec, spec_from_file_location
import math
import sys

import numpy as np

from finalists import RD, HERE, read, verify_slate, validation
from panel import (LOCK, digest, load_part, partition, pretty, write_once, require)
from evaluate import REFERENCE, reference

# Existing independent checks already recorded in the r001-r005 archives.
sys.path.insert(0, str(RD.parent/"r005/review"))
from bootstrap import intervals
from design import old, slots_for, boundary_order, validate_input, measure, doc
from audit_replays import emit, read_lines, check, summarize
from mechanisms import identities

spec = spec_from_file_location("prior_a4_audit",RD.parent/"r004/review/verify_learning.py")
learning = module_from_spec(spec)
spec.loader.exec_module(learning)

CODES = ("A3","A4","A6")
BASE = "independent"
METRICS = ("ndcg10","recall10","hit1","doc10","tokens")
PAIRS = [(a,b) for a in CODES for b in REFERENCE]+[("A4","A3"),("A6","A3"),("A6","A4")]


def cohort(stage):
    require(stage in ("validation","confirmation"),"Unknown stage")
    panels = {}
    for tag in (("explore","validation") if stage=="validation" else ("explore","validation","confirmation")):
        rows = load_part(tag)
        panels[tag] = [(r["qid"],r["source"]) for r in rows]
        if stage==tag:
            target=rows
    all_pairs=[p for v in panels.values() for p in v]
    require(len({q for q,s in all_pairs})==len({s for q,s in all_pairs})==len(all_pairs),
            "Query or source overlap")
    if stage=="confirmation":
        mapping=partition(all_pairs)
        require(len(mapping)==7326 and all(mapping[s]==k for k,items in panels.items() for q,s in items),
                "Source mapping changed")
    require(len(target)==1465,"Wrong stage size")
    return target


def closed_order(x):
    raw,seeds=x["raw"],x["seeds"]
    g=old.gaps(x)
    domain=[c for c in raw if c in seeds or raw[c]>=raw[seeds[-1]]-.03]
    return sorted(domain,key=lambda c:3*raw[c]+3*g[doc(c)],reverse=True)[:10]


def expected(row,ids,native,weights):
    x,local=row["x"],row["local"]
    k=old.fixed_pool(x,old.gaps(x))
    h=slots_for(x,local,k)
    p=boundary_order(x,local,h)[:10]
    t=learning.predict(learning.matrix(row,h,ids,native),h,weights)
    require(list(map(doc,p))==list(map(doc,t))==list(map(doc,h[:10])),"Source positions changed")
    a,b=x["seeds"][:2]
    active=x["raw"][a]-x["raw"][b]<=.025
    return dict(A3=(p,k),A4=(t,k),A6=(p,k) if active else (closed_order(x),[])),active


def contrast(x,y):
    d=x-y
    return dict(left=x.mean(),right=y.mean(),delta=d.mean(),
                better=int((d>0).sum()),worse=int((d<0).sum()),tied=int((d==0).sum()))


def decomposition(x,y):
    joint=(x>0)&(y>0)
    d=x-y
    return dict(rank_delta=d[joint].sum()/len(x),coverage_delta=d[~joint].sum()/len(x),
                rescued=int(((x>0)&(y==0)).sum()),lost=int(((x==0)&(y>0)).sum()))


def compare(stats,groups,sources):
    data={a:{k:np.array([v[k] for v in stats[a]],dtype=float) for k in METRICS} for a in stats}
    out=[]
    for name,mask in groups.items():
        indices=np.flatnonzero(mask)
        jobs,items=[],[]
        for a,b in PAIRS:
            if name!="all" and b not in (BASE,"A3","A4"):
                continue
            for m in METRICS:
                x,y=data[a][m][mask],data[b][m][mask]
                record=dict(group=name,n=len(indices),method=a,reference=b,metric=m,**contrast(x,y))
                extra=decomposition(x,y)
                if m=="ndcg10":
                    require(abs(record["delta"]-extra["rank_delta"]-extra["coverage_delta"])<1e-12,
                            "Inconsistent attribution")
                record.update(extra if m=="ndcg10" else dict.fromkeys(extra,""))
                items.append(record)
                jobs.append(x-y)
        limits=intervals(jobs,[sources[i] for i in indices])
        for item,(lo,hi) in zip(items,limits,strict=True):
            item.update(ci_low=lo,ci_high=hi)
        out.extend(items)
    return out


def verify_pairs(stage,reports,rows):
    want=read(HERE/(stage+"-pairs.json"))
    for a in CODES:
        for b,r in reports[a]["paired_ndcg10"].items():
            want.append(dict(method=a,reference=b,delta_ndcg10=r["delta"],ci95=r["ci95"]))
    found={(r["method"],r["reference"]):r for r in rows if r["metric"]=="ndcg10" and r["group"]=="all"}
    require(len(want)==len(found)==15 and {(r["method"],r["reference"]) for r in want}==set(found),
            "Unmatched paired results")
    for r in want:
        check(found[r["method"],r["reference"]],dict(delta=r["delta_ndcg10"],
              ci_low=r["ci95"][0],ci_high=r["ci95"][1]))


def audit(stage):
    validation()
    require(stage in ("confirmation","validation"),"Unknown stage")
    verify_slate(stage)
    reports=read(HERE/(stage+".json"))
    require(list(reports)==list(CODES),"Incomplete official results")
    if stage=="confirmation":
        require(verify_slate(stage)["entries"]==verify_slate("validation")["entries"],
                "Changed after validation")
    records={}
    for a in CODES:
        folder=HERE/"raw"/stage/a
        m=reports[a]
        require(m==read(folder/"metrics.json") and m["stage"]==stage and
                m["split"]==digest(LOCK.read_bytes()) and m["n_sources"]==m["n_queries"]==1465 and
                m["submission"]==verify_slate(stage)["entries"][a]["submission"],"Record mismatch")
        records[a]=read_lines(folder,m)

    panel=cohort(stage)
    ids=identities()
    native=set(ids.values())
    weights=read(RD/"agents/A4/submission/weights.bin")["weights"]
    sources=[r["source"] for r in panel]
    gold_open=[]
    active=[]
    diffs=[]
    stats={a:[] for a in (*REFERENCE,*CODES)}
    for row,*outputs in zip(panel,*(records[a] for a in CODES),strict=True):
        validate_input(row,ids)
        x=row["x"]
        raw,seeds=x["raw"],x["seeds"]
        require(set(x["near"])==set(seeds),"Seed alignment")
        diffs.extend(raw[b]-raw[a] for a,b in zip(seeds,seeds[1:]) if raw[b]>raw[a])
        for c in seeds:
            d,i=ids[c]
            require([ids[j] for j in x["near"][c]]==[(d,k) for k in range(i-1,i+2) if (d,k) in native],
                    "Incomplete neighbor edges")
        gold_open.append(ids[row["gold"]][1]==0)
        policies,on=expected(row,ids,native,weights)
        active.append(on)
        for name in stats:
            if name in REFERENCE:
                top,paid=reference(name,x,row["local"])
            else:
                top,paid=policies[name]
            m=measure(row,top,paid)
            m["extra_raw"]=len(raw)-len(seeds) if name in CODES else (0 if name==BASE else len(set(paid)-set(seeds)))
            stats[name].append(m)
        for a,r in zip(CODES,outputs,strict=True):
            require((r["qid"],r["source"])==(row["qid"],row["source"]) and
                    (r["ranking"],r["requested"])==policies[a],"Identity, ranking or request mismatch")
            check(stats[a][-1],r["candidate"])
            check(r,{name:stats[name][-1]["ndcg10"] for name in REFERENCE})
    summary={a:summarize(a,v,stats[BASE]) for a,v in stats.items()}
    for a,rep in reports.items():
        for name,st in rep["metrics"].items():
            check(summary[a if name=="candidate" else name],st)
    active=np.array(active,dtype=bool)
    opening=np.array(gold_open,dtype=bool)
    groups=dict(all=np.ones(len(sources),dtype=bool),opening=opening,body=~opening,
                gate_on=active,gate_off=~active)
    pairs=compare(stats,groups,sources)
    verify_pairs(stage,reports,pairs)
    destination=lambda tag:HERE/(stage+"-"+tag+".csv")
    emit(destination("metrics"),list(summary.values()))
    emit(destination("contrasts"),[r for r in pairs if r["group"]=="all"])
    emit(destination("cohorts"),[r for r in pairs if r["group"]!="all"])
    counts={k:int(m.sum()) for k,m in groups.items()}
    details=dict(stage=stage,counts=counts,source_overlap=0,checked_official_pairs=15,
                 native_chunks=len(ids),seed_inversions=len(diffs),max_inversion=max([0.]+diffs),
                 all_requests_and_rankings_match=True,signatures_checked=True)
    write_once(HERE/(stage+"-audit.json"),pretty(details))
    primary=next(r for r in pairs if (r["group"],r["method"],r["reference"],r["metric"])==
                 ("all","A6",BASE,"ndcg10"))
    print(details,flush=True)
    print("Primary comparison",json_round(primary),flush=True)


def json_round(values):
    return {k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in values.items()}


if __name__=="__main__":
    audit(sys.argv[1])
