"""Validate prospective single-request latency against the saved batch scores."""
import csv,json
from collections import Counter, defaultdict
import numpy as np
from validation_scores import DIR,HERE,DEST,sha,measure,load_data,unpack,local_costs,unique_cost,candidates,score_mix,save

def workloads(costs):
    with (DEST/"edits.csv").open() as f:
        edits={r['method']:r for r in csv.DictReader(f) if r['event']=='all'}
    with (DEST/"workloads.csv").open() as f:
        base=list(csv.DictReader(f))
    expanded=[]
    for r in base:
        if r['method']!='independent':
            continue
        q=float(r['queries_per_edit'])
        hit=float(r['ideal_cache_hit'])
        for column in costs:
            step=column['mean_ms']*(1-hit)
            expanded.append({**r,'method':column['method'],'extra_ms_query':step,
                    'ms_per_edit_excluding_common_search':float(r['ms_per_edit_excluding_common_search'])+q*step})
    assert len(expanded)==60
    save(DEST,"workloads_all.csv",base+expanded)
    cross=[]
    for r in costs:
        for other in ("local_contextual","anchor"):
            extra=edits[other]
            setup=float(extra["build_ms_doc"])/9
            delta=float(extra["mean_ms"])
            for hit in (0,.5,.9):
                for search in (0,1,5):
                    step=r['mean_ms']*(1-hit)-search
                    cross.append(dict(method=r['method'],against="dual_"+other,ideal_cache_hit=hit,
                                second_search_ms=search,q_per_edit_including_build=(setup+delta)/step if step>0 else "unbounded",
                                q_per_edit_warm_only=delta/step if step>0 else "unbounded"))
    save(DEST,"cosine_breakeven.csv",cross)

def evaluate():
    idx,loc,qs,naive,meta,panel=load_data()
    signatures,lengths=local_costs(panel)
    base=unpack(panel,loc,"main",0)
    with np.load(DIR/"controls/cosine_latency.npz",allow_pickle=False) as f:
        data=json.loads(f["data"].item())
    info=data["info"]
    assert info["script"]==sha((HERE/"cosine_timing.py").read_bytes())
    assert info["panel"]==meta["sha256"] and info["encoder"]==naive["encoder"]
    assert info["runtime"]["device"]=="cuda" and info["split"]=="train"
    qids=[r[0] for r in panel["rows"][:128]]
    counts=Counter()
    rows=[]
    for qid,k,ms,windows,tokens,mem,err,changed,top in data["rows"]:
        i=qids.index(qid)
        counts[qid,k]+=1
        query=qs[i]
        seeds=panel["rows"][i][2]
        keys=sorted(set(seeds)|set(candidates(seeds,panel["neighborhoods"],loc,k)),key=loc.get)
        assert len(keys)==windows and unique_cost(keys,signatures,lengths)[1]==tokens
        assert 0<=err<1e-4 and 0<ms<1e6 and mem>0
        rebuilt=score_mix(keys,base[i]["raw"],base[i]["local"],False)
        assert (top!=rebuilt)==changed and set(top)<=set(keys)
        rows.append(dict(query=qid,k=k,ms=ms,windows=windows,tokens=tokens,peak_mib=mem,max_score_error=err,
                         rank_changed=int(changed),metric_changed=int(measure(query,rebuilt)!=measure(query,top))))
    assert counts==Counter((q,k) for q in qids for k in (0,1,3,10))
    costs=[]
    for k in (0,1,3,10):
        subset=[r for r in rows if r["k"]==k]
        times=[r["ms"] for r in subset]
        costs.append(dict(method=f"cos{k}",n=len(times),mean_ms=np.mean(times),median_ms=np.median(times),
                          p95_ms=np.quantile(times,.95),peak_mib=max(r["peak_mib"] for r in subset),
                          max_error=max(r["max_score_error"] for r in subset),
                          rank_changed=sum(r["rank_changed"] for r in subset),metric_changed=sum(r["metric_changed"] for r in subset)))
    save(DEST,"cosine_costs.csv",costs)
    save(DEST,"cosine_requests.csv",rows)
    workloads(costs)
    print("Verified",len(rows),"latencies and ranks",[(r["method"],round(r["mean_ms"],2)) for r in costs])

if __name__=="__main__":
    assert __debug__
    evaluate()
