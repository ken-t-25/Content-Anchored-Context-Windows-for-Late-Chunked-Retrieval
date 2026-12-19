"""Deterministic evaluation of frozen validation scores. No model or index construction."""
from collections import defaultdict
import csv, json
from pathlib import Path
import numpy as np
from validation_scores import (
    COUNT,BLOCK,RAD,KS,RANGES,TIMED,PROTOCOL,DIR,HERE,OUT,DEST,save,measure,merge,rank,sha,
    baseline,candidates,load_data,unpack,compare,token_window,local_costs,unique_cost)

def tables(panel,methods,contrasts):
    results=[]
    intervals=[]
    base=np.asarray(methods["independent"])
    assert all(np.asarray(v).shape==base.shape for v in methods.values())
    for name,rows in methods.items():
        m=np.asarray(rows)
        d=m-base
        v,r,h=m.mean(axis=0)
        results.append(dict(panel=panel,method=name,n=len(base),ndcg10=v,recall10=r,hit1=h,
                       delta_ndcg=d[:,0].mean(),delta_recall=d[:,1].mean(),delta_hit1=d[:,2].mean(),
                       improved=int((d[:,0]>0).sum()),worsened=int((d[:,0]<0).sum()),
                       rescued=int((d[:,1]>0).sum()),lost=int((d[:,1]<0).sum())))
    # Scalar document bootstrap reduces to paired query bootstrap after the ID audit.
    differences={}
    for a,b in [(name,"independent") for name in methods if name!="independent"]+contrasts:
        delta=np.asarray(methods[a])-np.asarray(methods[b])
        for j,metric in enumerate(("ndcg10","recall10","hit1")):
            if j==0 or a in {"k3","k5","k10"}:
                differences[a,b,metric]=delta[:,j]
    columns=np.stack(list(differences.values()),axis=1)
    rng=np.random.default_rng(0)
    boot=np.empty((10000,len(differences)))
    n=len(base)
    for i in range(0,len(boot),100):
        picks=rng.integers(0,n,(100,n))
        weights=np.stack([np.bincount(z,minlength=n) for z in picks]).astype(float)
        boot[i:i+100]=(weights@columns)/n
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    for j,(a,b,metric) in enumerate(differences):
        intervals.append(dict(panel=panel,method=a,reference=b,metric=metric,n=n,delta=columns[:,j].mean(),
                              lo=lo[j],hi=hi[j],replicates=10000,seed=0))
    return results,intervals

def run():
    assert __debug__
    idx,loc,qs,naive,md,panel=load_data()
    assert len(set(q["source_doc_id"] for q in qs))==COUNT
    assert len(set(q["query_id"] for q in qs))==COUNT
    preserved=json.loads((OUT/"gaps/gaps.json").read_bytes())
    assert preserved["info"]["encoder"]==md["encoder"]
    baselines={name:baseline(file,idx,loc,idx["queries"]) for name,file in
             [("full","late"),("anchor","content_anchored-cap4096-k8-prefix0"),("local","local_contextual-cap1024")]}
    assert all(d["encoder"]==md["encoder"] for d in baselines.values())
    near=panel["neighborhoods"]
    size=dict(zip(panel["ids"],panel["sizes"],strict=True))
    signatures,length=local_costs(panel)
    methods=defaultdict(list)
    broader=defaultdict(list)
    cost=defaultdict(list)
    radius_tokens=defaultdict(list)
    perquery=[]
    candidate_diffs=[]
    rankdiffs=[]
    align=[]
    timing_data=[]
    if (DIR/"blocks/timing.npz").is_file():
        with np.load(DIR/"blocks/timing.npz",allow_pickle=False) as x:
            assert x["qids"].tolist()==[q["query_id"] for q in qs[:TIMED]]
            assert x["panel"].item()==md["sha256"] and x["script"].item()==sha((HERE/"validation_gpu.py").read_bytes())
            assert list(x["ks"])==list(KS)
            timings=x["values"]
            ts=x["scores"]
        assert np.isfinite(timings).all() and (timings>0).all()
        pos=0
    have_wide=all((DIR/"blocks"/f"wide{i:04d}.npz").exists() for i in range(0,RAD,BLOCK))
    for start in range(0,COUNT,BLOCK):
        chunk=unpack(panel,loc,"main",start)
        if start<RAD and have_wide:
            extra=unpack(panel,loc,"wide",start)
        for i,row in enumerate(chunk,start):
            q=qs[i]
            key=q["query_id"]
            raw=row["raw"]
            context=row["local"]
            a=panel["rows"][i][2]
            base=naive["per_query"][key]
            rebuilt=rank(raw,raw)
            diff=max(abs(raw[x]-raw[y]) for x,y in zip(a,rebuilt,strict=True))
            assert diff<=1e-4
            seeds,s1,s2=preserved["rows"][key]
            assert seeds==a[:2]
            align.append(max(abs(raw[x]-s) for x,s in zip(seeds,(s1,s2))))
            candidate_diffs.append(int(set(a)!=set(rebuilt)))
            rankdiffs.append(int(a!=rebuilt))
            pred,work=compare(q,a,near,loc,raw,context,length)
            assert abs(pred["independent"][0]-base["ndcg@10"])<1e-12
            assert pred["independent"][1]==base["recall@10"]
            for name,model in baselines.items():
                old=model["per_query"][key]
                ctx=old["ranking"]
                v=measure(q,ctx)
                assert abs(v[0]-old["ndcg@10"])<1e-12 and v[1]==old["recall@10"]
                pred[name]=v
                pred["dual_"+name]=measure(q,merge(a,ctx))
            for name,value in pred.items():
                methods[name].append(value)
            for k,v in work.items():
                ids=candidates(a,near,loc,k)
                cost[k].append((*v,*unique_cost(ids,signatures,length)))
            if i<RAD and have_wide:
                for h,key2 in (("independent","independent"),("zero","raw3"),("local","k3")):
                    broader[h].append(pred[key2])
                for kind in RANGES:
                    scores=extra[i-start][kind]
                    keys=list(scores)
                    assert keys==candidates(a,near,loc,3)
                    broader[kind].append(measure(q,merge(a,rank(keys,scores))))
                    radius_tokens[kind].append(sum(token_window(panel["wide"][c],c,size,kind) for c in keys))
                radius_tokens["local"].append(work[3][1])
                radius_tokens["zero"].append(0)
                radius_tokens["independent"].append(0)
            if i<TIMED and "timings" in locals():
                for j,k in enumerate(KS):
                    ms,mem,windows,tokens=timings[i,j]
                    assert [windows,tokens]==[work[k][0],cost[k][-1][4]]
                    ids=candidates(a,near,loc,k)
                    ct=dict(zip(ids,ts[pos:pos+len(ids)].tolist(),strict=True))
                    pos+=len(ids)
                    score_error=max(abs(ct[x]-context[x]) for x in ids)
                    assert score_error<1e-4
                    timing_data.append(dict(qid=key,k=k,ms=ms,allocated_mib=mem,windows=windows,tokens=tokens,
                                  score_error=score_error,rank_changed=int(merge(a,rank(ids,ct))!=merge(a,rank(ids,context)))))
            perquery.append(dict(qid=key,source=q["source_doc_id"],order_diff=rankdiffs[-1],set_diff=candidate_diffs[-1],
                         max_seed_error=diff,**{n:v[0] for n,v in pred.items()}))
    assert len(perquery)==COUNT and max(align)<1e-4
    DEST.mkdir(exist_ok=True)
    save(DEST,"per_query_ndcg.csv",perquery)
    print("Validated",COUNT,"ties",sum(rankdiffs),"seed membership",sum(candidate_diffs),"max gap error",max(align),flush=True)
    if timing_data:
        assert pos==len(ts)
        save(DEST,"per_query_cost.csv",timing_data)
    costs=[]
    for k in KS:
        sub=[r for r in timing_data if r["k"]==k]
        ms=[r["ms"] for r in sub]
        w,t,c,u,ut=np.array(cost[k]).mean(axis=0)
        row=dict(k=k,n=COUNT,mean_windows=w,mean_tokens=ut,candidate_coverage=c,n_timed=len(sub),
                 unique_inputs=u,tokens_before_dedup=t,queries_with_repeats=sum(x[0]!=x[3] for x in cost[k]))
        if ms:
            row.update(mean_ms=np.mean(ms),median_ms=np.median(ms),p95_ms=np.quantile(ms,.95),
                       peak_allocated_mib=max(r["allocated_mib"] for r in sub),max_score_error=max(r["score_error"] for r in sub),
                       rank_disagreements=sum(r["rank_changed"] for r in sub))
        costs.append(row)
    if timing_data:
        save(DEST,"costs.csv",costs)
    contrasts=[("k3","k5"),("k3","k10"),("k5","k10"),("k10","ctx_expanded"),("k10","score_cosine"),
               ("k10","score_z"),("k10","noexpand10"),("k3","noexpand3"),("k3","allseeds3")]
    for k in (3,5,10):
        for c in ("raw"+str(k),"borrow"+str(k),"dual_local","dual_anchor"):
            contrasts.append(("k"+str(k),c))
    scores,intervals=tables("validation",methods,contrasts)
    save(DEST,"metrics.csv",scores)
    save(DEST,"bootstrap.csv",intervals)
    if have_wide:
        scores,intervals=tables("radius",broader,[(v,"local") for v in ("zero",*RANGES)])
        for r in scores:
            r["extra_tokens"]=np.mean(radius_tokens[r["method"]])
        save(DEST,"radius.csv",scores)
        save(DEST,"radius_bootstrap.csv",intervals)
    print("Complete",len(methods),"policies, timed queries per k",len(timing_data)//len(KS),"radius",have_wide)

if __name__=="__main__":
    run()
