"""Main-only paired diagnostics from the verified per-query predictions."""
import gzip
import json
import sys
from itertools import combinations
import numpy as np

from recheck import bon, HERE, RD, read, emit, require, CODES
from design import BASE, GRID, REFERENCE
from bootstrap import intervals


def score(r):
    return np.where(r>0,1/np.log2(1+np.maximum(1,r)),0.)


def unpack(rows):
    methods = rows[0]["out"].keys()
    output = {}
    for k in methods:
        v = [r["out"][k] for r in rows]
        rank,doc,docs,tokens = np.asarray([x[:4] for x in v],dtype=float).T
        output[k] = dict(ndcg10=score(rank), recall10=(rank>0).astype(float),hit1=(rank==1).astype(float),
           doc10=doc,docs=docs,tokens=tokens,head=np.asarray([x[4] for x in v]),
           reranked=np.asarray([x[5] for x in v]),set_changed=np.asarray([x[6] for x in v]))
    return output


def contrast(a,b,keys):
    left,right = a["ndcg10"][keys],b["ndcg10"][keys]
    d = left-right
    joint = (left>0)&(right>0)
    return dict(n=len(d),delta=d.mean(),improved=int((d>0).sum()),worsened=int((d<0).sum()),
        equal=int((d==0).sum()),rescued=int(((left>0)&(right==0)).sum()),
        lost=int(((left==0)&(right>0)).sum()),rank_contribution=d[joint].sum()/len(d),
        coverage_contribution=d[~joint].sum()/len(d),to_first=int(((left==1)&(right<1)).sum()),
        from_first=int(((left<1)&(right==1)).sum()),head_changes=int((a["head"][keys]!=b["head"][keys]).sum()),
        doc_gain=int((a["doc10"][keys]>b["doc10"][keys]).sum()),
        doc_loss=int((a["doc10"][keys]<b["doc10"][keys]).sum()),
        delta_docs=(a["docs"][keys]-b["docs"][keys]).mean(),
        delta_tokens=(a["tokens"][keys]-b["tokens"][keys]).mean())


def gate_expected(v):
    target = v["A6"]
    opened,shut = v[BASE],v["closed"]
    rows = []
    for mode in ("tokens","active"):
        p = (target["tokens"].mean()/opened["tokens"].mean() if mode=="tokens"
             else (target["tokens"]>0).mean())
        require(0<p<1 and not shut["tokens"].any(),"Invalid mixture")
        mean = {k:p*opened[k]+(1-p)*shut[k] for k in ("ndcg10","recall10","hit1","doc10","tokens")}
        rows.append((dict(match=mode,probability=p,**{k:x.mean() for k,x in mean.items()},
                         delta=(target["ndcg10"]-mean["ndcg10"]).mean()),target["ndcg10"]-mean["ndcg10"]))
    return rows


def verify_official(comparisons):
    official = read(HERE/"validation-pairs.json")
    for a,r in read(HERE/"validation.json").items():
        for b,m in r["paired_ndcg10"].items():
            official.append(dict(method=a,reference=b,ci95=m["ci95"],delta_ndcg10=m["delta"]))
    known = {(r["method"],r["reference"]):r for r in comparisons}
    require(len(known)==len(comparisons) and len(official)==39,"Missing reference pair")
    for p in official:
        r = known[p["method"],p["reference"]]
        require(np.allclose([r["delta"],r["ci_low"],r["ci_high"]],
                [p["delta_ndcg10"],*p["ci95"]],rtol=0,atol=1e-12),"Official bootstrap mismatch")


def diagnose(stage):
    bon.main_only()
    bon.check_rules(RD)
    require(stage in ("explore","validation"),"Invalid stage")
    with gzip.open(HERE/"raw"/stage/"audit.jsonl.gz","rt",encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    ids = [r["source"] for r in rows]
    v = unpack(rows)
    fixed = read(HERE/"constant.json")["method"]
    group = lambda key:np.asarray([r[key] for r in rows])
    on,conflict,correct = group("on"),group("conflict"),group("leading_correct")
    close = group("span")<.06
    eligible = group("in_k")
    w = v[BASE]["ndcg10"]-v["K0"]["ndcg10"]
    scopes = dict(all=np.ones(len(rows),bool),gate_on=on,gate_off=~on,agree=~conflict,
        lead_le01=group("near_tie"),first_chunk=group("first_chunk"),later_chunk=~group("first_chunk"),
        gold_first=group("first_gold"),gold_later=~group("first_gold"),
        conflict_raw_right=conflict&group("raw_correct"),conflict_local_right=conflict&group("local_correct"),
        conflict_both_wrong=conflict&~group("raw_correct")&~group("local_correct"),
        conflict=conflict,leader_right=correct,leader_wrong=~correct,span_lt06=close,span_ge06=~close,
        bonus_helped=w>0,bonus_hurt=w<0,bonus_tied=w==0,eligible=eligible,
        many_sources=group("sources")>=6,few_sources=group("sources")<6)
    contrasts = []
    for a in CODES:
        for b in (*REFERENCE, *GRID, "full+B","C3+B","prior_gate","raw+B","M+B","closed"):
            contrasts.append((a,b))
    contrasts.extend((a,b) for b,a in combinations(CODES,2))
    contrasts.extend([("A6","gate_zero"),("A6","gate_keep"),("prior_gate","M+B"),
                      ("prior_gate","closed"),("C3+B",BASE),("C3+B","cos3"),("full+B","cos10")])
    contrasts.extend((a,b) for a in GRID for b in (BASE,"independent") if a!=b)
    core = [(a,b) for a in CODES[:-1] for b in (BASE,"K50","K0",fixed,"C3+B")]
    core.extend([("A6",b) for b in ("prior_gate",BASE,"gate_zero","gate_keep","closed","independent")])
    core.extend([(BASE,"K0"),("K50",BASE),("K0",BASE),("C3+B",BASE),(fixed,BASE),
                 (BASE,"M+B"),("prior_gate","M+B")])
    contrasts.extend(core)
    core = [(a,b) for a,b in dict.fromkeys(core) if a!=b]
    pairs, secondary, groups, mixtures, jobs = [],[],[],[],[]
    for a,b in dict.fromkeys(contrasts):
        rec = dict(method=a,reference=b,**contrast(v[a],v[b],scopes["all"]))
        pairs.append(rec)
        jobs.append((rec,v[a]["ndcg10"]-v[b]["ndcg10"]))
    for a,b in core:
        for key in ("recall10","hit1","doc10","docs","tokens"):
            diff = v[a][key]-v[b][key]
            rec = dict(method=a,reference=b,metric=key,delta=diff.mean(),
                       higher=int((diff>0).sum()),lower=int((diff<0).sum()))
            secondary.append(rec)
            jobs.append((rec,diff))
        for tag,mask in scopes.items():
            if mask.any():
                groups.append(dict(method=a,reference=b,group=tag,**contrast(v[a],v[b],mask)))
    for item,vec in gate_expected(v):
        mixtures.append(item)
        jobs.append((item,vec))
    interactions=[]
    for metric in ("ndcg10","recall10","hit1","doc10","tokens"):
        gated = v["A6"][metric]-v["prior_gate"][metric]
        always = v[BASE][metric]-v["M+B"][metric]
        require(np.array_equal(gated,np.where(on,always,0.)),"Gate did not isolate allocation")
        item = dict(metric=metric,gated=gated.mean(),always=always.mean(),
                    difference=(gated-always).mean(),open_group=always[on].mean(),
                    closed_group=always[~on].mean())
        interactions.append(item)
        jobs.append((item,gated-always))
    ci = intervals([vec for item,vec in jobs],ids)
    for (r,vec),(lo,hi) in zip(jobs,ci,strict=True):
        r.update(ci_low=lo,ci_high=hi)
    if stage=="validation":
        verify_official(pairs)
    effects=[]
    for a in [*GRID,*CODES[:-1]]:
        z = v[a]
        restored = (z["doc10"]>v[BASE]["doc10"])
        harmed = (z["doc10"]<v[BASE]["doc10"])
        effects.append(dict(method=a,reranked=int(z["reranked"].sum()),changed_set=int(z["set_changed"].sum()),
            doc_gained=int(restored.sum()),doc_gains_hit=int(z["recall10"][restored].sum()),
            doc_lost=int(harmed.sum()),doc_losses_hit=int(v[BASE]["recall10"][harmed].sum()),
            keep_gains=int(((w>0)&(z["ndcg10"]>=v[BASE]["ndcg10"])).sum()),
            undo_harm=int(((w<0)&(z["ndcg10"]>=v["K0"]["ndcg10"])).sum()),
            new_harm=int(((w==0)&(z["ndcg10"]<v[BASE]["ndcg10"])).sum()),
            local_ceiling=eligible.mean(),helped_n=int((w>0).sum()),hurt_n=int((w<0).sum())))
    bill = []
    for key in ("all","gate_on","gate_off"):
        m=scopes[key]
        for a in ("A6","prior_gate",BASE,"closed"):
            s = v[a]
            def tail(vec):
                return int(np.quantile(vec[m],.95,method="inverted_cdf"))
            bill.append(dict(group=key,method=a,n=int(m.sum()),ndcg10=s["ndcg10"][m].mean(),
                recall10=s["recall10"][m].mean(),doc10=s["doc10"][m].mean(),
                tokens=s["tokens"][m].mean(),p95=tail(s["tokens"]),peak=int(s["tokens"][m].max()),
                extra_raw=group("extra")[m].mean(),extra_p95=tail(group("extra"))))
    for name,values in (("pairs",pairs),("secondary",secondary),("groups",groups),("tradeoffs",effects),
                        ("mixtures",mixtures),("bills",bill),("interaction",interactions)):
        emit(HERE/(stage+"-"+name+".csv"),values)
    print(stage,len(rows),"sources",len(pairs),"primary contrasts",len(jobs),"intervals")


if __name__=="__main__":
    diagnose(sys.argv[1])
