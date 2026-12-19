"""Secondary, post hoc quality checks. Read immutable scored candidates only."""
import csv
from collections import defaultdict
import numpy as np
from validation_scores import (load_data, local_costs, unique_cost, unpack, measure, candidates, rank,
    score_mix, merge, fusion, WEIGHTS, KS, DIR, DEST, BLOCK, COUNT, save)
from evaluate_validation import tables

def decompose(rows, name):
    a = np.asarray(rows["independent"])[:,0]
    b = np.asarray(rows[name])[:,0]
    delta=b-a
    groups = {"new_hit":(a==0)&(b>0), "lost_hit":(a>0)&(b==0),
              "retained":(a>0)&(b>0), "neither":(a==0)&(b==0)}
    assert sum(m.sum() for m in groups.values()) == len(a)
    out=[]
    for group,mask in groups.items():
        d=delta[mask]
        out.append(dict(method=name,group=group,n=len(d),improved=int((d>0).sum()),
                        worse=int((d<0).sum()),contribution=d.sum()/len(a)))
    assert abs(sum(r["contribution"] for r in out)-delta.mean())<1e-12
    return out

def analyze():
    idx, loc, qs, naive, md, panel = load_data()
    signatures,lengths=local_costs(panel)
    methods=defaultdict(list)
    work=defaultdict(list)
    paths=[]
    score_rows=[]
    with (DEST/"per_query_ndcg.csv").open() as file:
        recorded=list(csv.DictReader(file))
    assert len(recorded)==COUNT
    near=panel["neighborhoods"]
    for i in range(0,COUNT,BLOCK):
        for j, row in enumerate(unpack(panel,loc,"main",i), i):
            q=qs[j]
            a=panel["rows"][j][2]
            assert recorded[j]["qid"]==q["query_id"]
            raw,context=row["raw"],row["local"]
            target,=q["relevance"]
            preds={"independent":a}
            for k in KS:
                label=str(k)
                sub=candidates(a,near,loc,k)
                expanded=sorted(set(a)|set(sub),key=loc.get)
                preds["k"+label]=merge(a,rank(sub,context))
                # Score both channels on every candidate. Covers all ten original hits, even for k<10.
                preds["cos"+label]=score_mix(expanded,raw,context,False)
                work["cos"+label].append((len(expanded),*unique_cost(expanded,signatures,lengths)))
                if k==3:
                    ctx=rank(sub,context)
                    # Secondary short-list weight sweep. Pure context fills unused slots in seed order.
                    for x,y in WEIGHTS:
                        fused=fusion(a,ctx,x,y)
                        preds[f"rank3_{x}_{y}"]=(fused+[c for c in a if c not in fused])[:10]
                    assert preds["rank3_2_1"]==preds["k3"]
                if k in (3,5,10):
                    # Only compare like with like for the low-budget variant.
                    # Untouched seeds outside the scored set retain their original cosine.
                    mix={c:2*raw[c]+(context[c] if c in sub else raw[c]) for c in expanded}
                    preds["partial"+label]=rank(expanded,mix)
            preds["cos0"]=score_mix(sorted(a,key=loc.get),raw,context,False)
            preds["z10"]=score_mix(list(raw),raw,context,True)
            assert preds["cos10"]==preds["partial10"]
            for method,r in preds.items():
                v=measure(q,r)
                methods[method].append(v)
                reference={"cos10":"score_cosine","z10":"score_z"}.get(method,method)
                if reference in recorded[j]:
                    assert abs(float(recorded[j][reference])-v[0]) < 1e-12
            score_rows.append(dict(qid=q["query_id"],source=q["source_doc_id"],
                             **{name:rows[-1][0] for name,rows in methods.items()}))
    contrasts=[("cos10","k10"),("cos10","z10"),("cos10","cos0"),
               ("cos3","cos10"),("partial3","cos10"),("partial3","k3"),
               ("cos3","k3"),("cos5","cos10"),("cos10","k3")]
    m,ci=tables("secondary",methods,contrasts)
    totals=[]
    for k in KS:
        name="cos"+str(k)
        w,u,t=np.mean(work[name],axis=0)
        totals.append(dict(method=name,mean_windows=w,unique_inputs=u,mean_tokens=t))
    for method in ("k3","k5","k10","cos10","cos3","partial3","cos0"):
        paths.extend(decompose(methods,method))
    save(DEST,"secondary.csv",m)
    save(DEST,"secondary_bootstrap.csv",ci)
    save(DEST,"secondary_work.csv",totals)
    save(DEST,"secondary_queries.csv",score_rows)
    save(DEST,"decomposition.csv",paths)
    print("Validated",len(score_rows),"rows and",len(methods),"secondary conditions")

if __name__=="__main__":
    assert __debug__
    analyze()
