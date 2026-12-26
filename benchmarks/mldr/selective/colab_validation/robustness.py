"""Sensitivity checks for first-stage near ties, score fusion and document sampling."""
import csv
from collections import defaultdict
import numpy as np
from validation_scores import DEST,save
from evaluate_transfer import clustered
from analyze import paired

def table(n):
    with (DEST/(n+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))

def grade(x):
    return np.column_stack([x,x>0,x==1])

def local():
    rows=table("per_query_ndcg")
    keep=np.array([r["order_diff"]=="0" for r in rows])
    assert len({r["source"] for r in rows})==len(rows)
    assert len(rows)==7326 and keep.sum()==7273
    extra=table("secondary_queries")
    assert [r["qid"] for r in rows]==[r["qid"] for r in extra]
    def v(col):
        src=rows if col in rows[0] else extra
        return np.array([float(r[col]) for r in src])
    base=grade(v("independent"))
    records=[]
    for name in ("k3","k5","k10","cos0","cos3","cos10","score_z"):
        change=grade(v(name))-base
        for label,data in (("all",change),("stable_order",change[keep])):
            ci=paired(data)
            for j,metric in enumerate(("ndcg10","recall10","hit1")):
                records.append(dict(method=name,panel=label,n=len(data),metric=metric,
                   delta=data[:,j].mean(),lo=ci[j,0],hi=ci[j,1]))
    save(DEST,"robustness.csv",records)
    events=table("events")
    groups=defaultdict(list)
    for r in events:
        groups[r["method"],r["position"]].append(r)
    costs=[]
    for (method,position),sample in sorted(groups.items()):
        assert len(sample)==180 and len({r['source'] for r in sample})==60
        costs.append(dict(method=method,position=position,n=len(sample),
                **{k:np.mean([float(r[k]) for r in sample]) for k in ("ms","tokens","writes","calls")}))
    save(DEST,"position.csv",costs)
    cols=[]
    for method in ("naive","local_contextual","anchor"):
        sample=[r for r in events if r["method"]==method]
        vals=np.array([float(r["ms"]) for r in sample])
        for label,mask in (("all",np.ones(len(sample),dtype=bool)),("after_first_ten_sources",np.arange(len(sample))>=90)):
            affected=vals[mask]
            src=[r["source"] for i,r in enumerate(sample) if mask[i]]
            lo,hi=clustered(src,affected)
            cols.append(dict(method=method,filter=label,n=len(affected),mean_ms=affected.mean(),
                         median_ms=np.median(affected),p95_ms=np.quantile(affected,.95),mean_lo=lo,mean_hi=hi))
    save(DEST,"refresh_sensitivity.csv",cols)
    print("Checked tie sensitivity and intervention panel")

def external():
    rows=table("transfer_queries")
    out=[]
    for name in ("covidqa","insurance"):
        def read(model):
            return [r for r in rows if r["dataset"]==name and r["model"]==model]
        j=read("jina")
        b=read("insent")
        assert [(r["qid"],r["source"]) for r in j]==[(r["qid"],r["source"]) for r in b]
        for method in ("k3","cos3","cos10","local","dual_local"):
            def delta(data):
                return np.array([float(r[method])-float(r["independent"]) for r in data])
            diff=delta(b)-delta(j)
            lo,hi=clustered([r["source"] for r in j],diff)
            out.append(dict(dataset=name,method=method,n=len(diff),jina_gain=delta(j).mean(),
                            insent_gain=delta(b).mean(),gain_difference=diff.mean(),lo=lo,hi=hi))
    save(DEST,"transfer_interactions.csv",out)
    print("Checked paired differences in gains between encoders")

if __name__=="__main__":
    assert __debug__
    local()
    if (DEST/"transfer_queries.csv").exists():
        external()
