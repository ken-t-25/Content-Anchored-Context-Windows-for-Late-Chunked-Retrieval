"""Score the four frozen external checks and bootstrap paired source clusters."""
from collections import defaultdict
import csv,json
import numpy as np
from validation_scores import DIR,DEST,measure,merge,save,rank,score_mix

def adjacent(ids,seeds):
    return sorted({k for j in seeds for k in (j-1,j,j+1)
                   if 0<=k<len(ids) and ids[j].rpartition("_")[0]==ids[k].rpartition("_")[0]})

def missed_answers(dataset,model,n,old,in_pool,new_hits,lost):
    """Decompose original misses without assigning relevance to other chunks."""
    assert 0<=old<=in_pool<=n and 0<=new_hits<=in_pool-old and 0<=lost<=old
    return dict(dataset=dataset,model=model,n=n,initial_hits=old,misses=n-old,
                reachable=in_pool-old,reachable_share=(in_pool-old)/(n-old) if n>old else None,
                recovered=new_hits,displaced=lost,net_gain=new_hits-lost,
                final_hits=old+new_hits-lost,still_outside=n-in_pool)

def opportunity_table(summary,opportunities):
    with (DEST/"metrics.csv").open() as f:
        main={r["method"]:r for r in csv.DictReader(f)}
    with (DEST/"costs.csv").open() as f:
        budget=next(r for r in csv.DictReader(f) if r["k"]=="3")
    n=int(budget["n"])
    in_pool=round(n*float(budget["candidate_coverage"]))
    old=round(n*float(main["independent"]["recall10"]))
    rows=[missed_answers("mldr","jina",n,old,in_pool,int(main["k3"]["rescued"]),int(main["k3"]["lost"]))]
    assert rows[0]["final_hits"]==round(n*float(main["k3"]["recall10"]))
    for x in opportunities:
        if x["k"]!=3:
            continue
        sel=next(r for r in summary if r["encoder"]==x["model"] and r["dataset"]==x["dataset"] and r["method"]=="k3")
        row=missed_answers(x["dataset"],x["model"],x["n"],x["original_hits"],x["candidate_hits"],sel["rescues"],sel["losses"])
        assert row["final_hits"]==round(sel["recall10"]*x["n"])
        rows.append(row)
    save(DEST,"opportunity_k3.csv",rows)

def add_secondary(ids,ranks,record):
    """Use both recorded channels for an exploratory comparison without new model work."""
    qid,pool,raw,ctx=record
    seeds=ranks["independent"]
    assert pool==adjacent(ids,seeds) and np.isfinite([raw,ctx]).all()
    a=dict(zip(pool,raw,strict=True))
    c=dict(zip(pool,ctx,strict=True))
    assert rank(pool,a)==seeds
    small=adjacent(ids,seeds[:3])
    assert merge(seeds,rank(small,c))==ranks["k3"]
    return dict(k10=merge(seeds,rank(pool,c)),cos10=score_mix(pool,a,c,False),
                cos3=score_mix(sorted(set(seeds)|set(small)),a,c,False))

def clustered(source,delta):
    groups=defaultdict(list)
    for doc,d in zip(source,delta,strict=True):
        groups[doc].append(d)
    if len(groups)<2:
        return None,None
    totals=np.array([sum(v) for v in groups.values()])
    sizes=np.array([len(v) for v in groups.values()])
    rng=np.random.default_rng(0)
    draws=[]
    for _ in range(100):
        selected=rng.integers(0,len(sizes),(100,len(sizes)))
        draws.extend(totals[selected].sum(1)/sizes[selected].sum(1))
    return np.quantile(draws,[.025,.975])

def run(preview=False):
    assert __debug__
    keysets={}
    summary=[]
    perquery=[]
    coverage=[]
    comparisons=[]
    opportunity=[]
    for name in ("covidqa","insurance"):
        for model in ("jina","insent"):
            path=DIR/"transfer"/(model+"_"+name+".npz")
            if not path.exists():
                raise FileNotFoundError(path)
            with np.load(path,allow_pickle=False) as z:
                data=json.loads(z["data"].item())
            second=path.with_name("scores_"+path.name)
            if second.is_file():
                with np.load(second,allow_pickle=False) as z:
                    record=json.loads(z["data"].item())
                extra=record.pop("component_scores")
                assert record==data
                data["component_scores"]=extra
            info=data["info"]
            assert info["source"]["split"]=="train"
            assert info["model"]==dict(jina="jinaai/jina-embeddings-v2-small-en",
                                      insent="illuin-conteb/modernbert-large-insent")[model]
            assert info["dataset"].replace("-","")==name
            assert info["settings"]==dict(k=3,cap=1024,weights=[2,1],radius=1)
            q=data["queries"]
            cov=info["coverage"]
            assert cov["eligible_queries"]==len(q)
            ref=(info["source"],info["fp"],[(s[0],s[1],s[2]) for s in q])
            assert keysets.setdefault(name,ref)==ref
            coverage.append(dict(dataset=name,model=model,source_revision=info["source"]["revision"],
                    model_revision=info["revision"],total_docs=cov["source_documents"],eligible_docs=cov["eligible_documents"],
                    total_queries=cov["source_queries"],eligible_queries=len(q),chunks=cov["eligible_chunks"],
                    strict_queries=info["standard_coverage"]["eligible_queries"],case_only=info["case_only"],
                    oversize_solo=info.get("oversize_solo"),larger_context=info.get("context_windows")))
            if not q:
                continue
            ids=data["chunk_ids"]
            assert len(set(ids))==len(ids)==cov["eligible_chunks"]
            assert len(set(s[0] for s in q))==len(q)
            for k in (1,3,10):
                found=prior=following=potential=0
                for qid,doc,rel,ranks in q:
                    target=int(next(iter(rel)))
                    a=ranks["independent"]
                    found+=int(target in a)
                    prior+=int(target-1 in a[:k] and ids[target-1].rpartition("_")[0]==doc)
                    following+=int(target+1 in a[:k] and ids[target+1].rpartition("_")[0]==doc)
                    potential+=int(target in set(a)|set(adjacent(ids,a[:k])))
                opportunity.append(dict(dataset=name,model=model,k=k,n=len(q),unique_targets=len({next(iter(v[2])) for v in q}),
                                    prior_in_seeds=prior,following_in_seeds=following,original_hits=found,
                                    candidate_hits=potential,reachable_misses=potential-found))
            rows=defaultdict(list)
            sources=[]
            extra=data.get("component_scores")
            if extra is not None:
                assert len(extra)==len(q)
            for i,(qid,doc,rel,ranks) in enumerate(q):
                sources.append(doc)
                target,=rel
                assert rel[target]==1 and ids[int(target)].rpartition("_")[0]==doc
                assert set(ranks)=={"independent","local","k3","dual_local"}
                assert merge(ranks["independent"],ranks["local"])==ranks["dual_local"]
                seeds=ranks["independent"]
                possible=set(seeds)
                for j in seeds[:3]:
                    for k in (j-1,j+1):
                        if 0<=k<len(ids) and ids[j].rpartition("_")[0]==ids[k].rpartition("_")[0]:
                            possible.add(k)
                assert set(ranks["k3"])<=possible
                if extra is not None:
                    assert extra[i][0]==qid
                    ranks.update(add_secondary(ids,ranks,extra[i]))
                for k,r in ranks.items():
                    assert all(0<=p<len(ids) for p in r)
                    rows[k].append(measure({"relevance":{int(target):1}},r))
                perquery.append(dict(dataset=name,model=model,qid=qid,source=doc,**{k:v[-1][0] for k,v in rows.items()}))
            base=np.asarray(rows["independent"])
            for lhs,rhs in [("k3","dual_local"),("cos10","k10"),("cos10","k3"),("cos3","k3"),("cos3","cos10")]:
                if lhs in rows and rhs in rows:
                    diff=(np.asarray(rows[lhs])-np.asarray(rows[rhs]))[:,0]
                    lo,hi=clustered(sources,diff)
                    comparisons.append(dict(dataset=name,model=model,method=lhs,reference=rhs,
                                            delta=diff.mean(),lo=lo,hi=hi))
            for k,mat in rows.items():
                v=np.asarray(mat)
                d=v-base
                lo,hi=clustered(sources,d[:,0])
                summary.append(dict(dataset=name,encoder=model,method=k,queries=len(q),sources=len(set(sources)),
                      ndcg10=v[:,0].mean(),recall10=v[:,1].mean(),hit1=v[:,2].mean(),delta=d[:,0].mean(),
                      lo=lo,hi=hi,rescues=int((d[:,1]>0).sum()),losses=int((d[:,1]<0).sum())))
    if preview:
        return summary,comparisons,opportunity
    DEST.mkdir(exist_ok=True)
    save(DEST,"transfer_coverage.csv",coverage)
    if summary:
        save(DEST,"transfer.csv",summary)
        save(DEST,"transfer_contrasts.csv",comparisons)
        save(DEST,"transfer_opportunity.csv",opportunity)
        opportunity_table(summary,opportunity)
        columns="dataset model qid source independent k3 local dual_local k10 cos10 cos3".split()
        save(DEST,"transfer_queries.csv",[{k:r.get(k,"") for k in columns} for r in perquery])
    print("Verified",len(coverage),"external panels,",len(perquery),"query-model pairs")

if __name__=="__main__":
    run()
