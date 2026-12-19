"""Main-only paired diagnostics from the verified per-query predictions."""
import gzip
import csv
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
           reranked=np.asarray([x[5] for x in v]),set_changed=np.asarray([x[6] for x in v]),
           source1=np.asarray([x[7] for x in v]),seed1=np.asarray([x[8] for x in v]),
           first1=np.asarray([x[9] for x in v]))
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
        head_source_changes=int((a["source1"][keys]!=b["source1"][keys]).sum()),
        doc_gain=int((a["doc10"][keys]>b["doc10"][keys]).sum()),
        doc_loss=int((a["doc10"][keys]<b["doc10"][keys]).sum()),
        delta_docs=(a["docs"][keys]-b["docs"][keys]).mean(),
        delta_tokens=(a["tokens"][keys]-b["tokens"][keys]).mean())


def gate_expected(v):
    target = v["A6"]
    opened,shut = v["P"],v["closed"]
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
    on,conflict,why = group("on"),group("conflict"),group("why")
    single=group("same_count")==1
    scopes=dict(all=np.ones(len(rows),bool),gate_on=on,gate_off=~on,conflict=conflict,agree=~conflict,
        gold_first=group("first_gold"),gold_later=~group("first_gold"),seed=group("in_seeds"),
        gold_end_seed=group("end_seed"),gold_body_no_known_end=~(group("end_seed")|group("first_gold")),
        neighbor=~group("in_seeds")&(group("within")>0),single=single,
        multiple=group("same_count")>1,adjacent=group("adjacent"),
        farther=(group("within")>1)&~group("adjacent"),
        conflict_close=conflict&group("close_head"),conflict_far=conflict&~group("close_head"),
        crossed=group("crossed"),doc_first=group("head_source_ok"),miss_doc=~group("head_source_ok"))
    scopes.update(veto=group("veto"),broad=group("broad"),specific=~group("broad"),
        challenged=group("challenged"),broad_body=group("broad")&~group("first_gold"),
        broad_opening=group("broad")&group("first_gold"),
        specific_body=~group("broad")&~group("first_gold"),
        specific_opening=~group("broad")&group("first_gold"))
    scopes.update({key:why==key for key in sorted(set(why))})
    scopes.update({key:group("form")==key for key in ("brief","definition","digits","other")})
    contrasts=[(a,b) for a in CODES for b in (*REFERENCE,*GRID,"full+B","C3+B",
                    "prior_gate","raw+B","closed","G","K100","P","T","Q","gate3")]
    contrasts.extend((a,b) for b,a in combinations(CODES,2))
    contrasts.extend([(BASE,"K100"),(BASE,"full+B"),(BASE,"independent"),
                      ("G","K100"),("G","independent"),("G","prior_gate")])
    contrasts.extend((a,BASE) for a in GRID if a!=BASE)
    core=[(a,b) for a in CODES[:-1] for b in (BASE,"D","L",fixed,"K100")]
    core.extend([("A6",b) for b in ("G",BASE,"K100","closed","independent")])
    core.extend([("D",BASE),("L",BASE),(BASE,"K100"),("G","K100")])
    core.extend([(j,BASE) for j in ("P","T","Q")])
    core.extend((j,ref) for j in CODES[:5] for ref in ("P","T","Q"))
    core.extend([("A6","P"),("G",BASE),("G","gate3")])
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
        gated = v["A6"][metric]-v["G"][metric]
        always = v["P"][metric]-v[BASE][metric]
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
    h=v[BASE]
    upper=group("best")
    upper=score(np.where(upper<=10,upper,0))
    require(np.all(upper>=h["ndcg10"]),"Invalid within-document bound")
    for a in [*GRID,"P","T","Q",*CODES[:-1]]:
        z = v[a]
        for k in ("source1","doc10","docs","tokens"):
            require(np.array_equal(h[k],z[k]),"Position or cost changed")
        require(np.all(z["ndcg10"]<=upper) and np.array_equal(
                z["ndcg10"][single],h["ndcg10"][single]),"Impossible movement")
        pos = (z["hit1"]>h["hit1"])
        neg = (z["hit1"]<h["hit1"])
        require(not np.any(pos & (why!="can_promote")),"Wrong source recovery")
        effects.append(dict(method=a,reranked=z["reranked"].sum(),changed_set=z["set_changed"].sum(),
            changed_head=(z["head"]!=h["head"]).sum(),up=pos.sum(),down=neg.sum(),
            up_adj=(pos&group("adjacent")).sum(),up_first=(pos&group("first_gold")).sum(),
            down_first=(neg&group("first_gold")).sum(),up_neighbor=(pos&~group("in_seeds")).sum(),
            down_neighbor=(neg&~group("in_seeds")).sum(),
            head_is_first=z["first1"].sum(),head_is_seed=z["seed1"].sum()))
    # Map the original r003 K100 diagnosis onto the actual frozen source slots.
    baseline=v["K100"]
    within=group("within")
    categories=dict(internal=within>1,already=baseline["hit1"]==1,
                    cross=(within==1)&(baseline["hit1"]==0),missing=within==0)
    require(np.all(np.sum(list(categories.values()),axis=0)==1),"Non-exclusive historical cohorts")
    prior={r["quantity"]:int(float(r["count_or_sum"])) for r in csv.DictReader(
           (RD.parent/"r003"/"review"/(stage+"-limits.csv")).open(encoding="utf8"))}
    require(categories["internal"].sum()==prior["same_source_blocks_first"]+prior["same_source_beyond_10"]
        and categories["cross"].sum()==prior["other_source_blocks_first"]
        and categories["already"].sum()==prior["first"]
        and categories["missing"].sum()==prior["outside_k"]+prior["outside_neighborhood"],"Changed historical strata")
    transitions=[]
    for a in ("H","D","L","G","P","T","Q",*CODES):
        for tag,mask in categories.items():
            transitions.append(dict(method=a,group=tag,reachable_by_slots=int(((upper==1)&mask).sum()),
                               **contrast(v[a],baseline,mask)))
    emit(HERE/(stage+"-bottleneck.csv"),transitions)
    positions=[]
    for a in CODES[:-1]:
        z=v[a]
        changed=z["head"]!=h["head"]
        for group_name,mask in (("to_opening",changed&z["first1"]),
                ("from_opening",changed&h["first1"]),("body_to_body",changed&~h["first1"]&~z["first1"]),
                ("unchanged_head",~changed)):
            if mask.any():
                positions.append(dict(method=a,move=group_name,**contrast(z,h,mask)))
    emit(HERE/(stage+"-position.csv"),positions)
    for key in ("ndcg10","doc10","hit1","tokens","head","source1"):
        require(np.array_equal(v["A6"][key],np.where(on,v["P"][key],v["closed"][key])),"Gate discrepancy")
    limits=[]
    def record(name,n):
        limits.append(dict(quantity=name,count_or_sum=n,per_query=n/len(rows)))
    for key in sorted(set(why)):
        record(key,int((why==key).sum()))
    record("ndcg10_bound",upper.sum())
    record("hit1_bound",(upper==1).sum())
    record("recall10_bound",(upper>0).sum())
    record("possible_recall_additions",((upper>0)&(h["recall10"]==0)).sum())
    record("hindsight_grid",np.maximum.reduce([v[k]["ndcg10"] for k in GRID]).sum())
    record("hindsight_five_plus_H",np.maximum.reduce([v[k]["ndcg10"] for k in (*CODES[:-1],BASE)]).sum())
    record("hindsight_D_or_L",np.maximum(v["D"]["ndcg10"],v["L"]["ndcg10"]).sum())
    emit(HERE/(stage+"-limits.csv"),limits)
    bill = []
    for key in ("all","gate_on","gate_off"):
        m=scopes[key]
        for a in ("A6","G",BASE,"P","K100","closed"):
            s = v[a]
            def tail(vec):
                return int(np.quantile(vec[m],.95,method="inverted_cdf"))
            bill.append(dict(group=key,method=a,n=int(m.sum()),ndcg10=s["ndcg10"][m].mean(),
                recall10=s["recall10"][m].mean(),hit1=s["hit1"][m].mean(),doc10=s["doc10"][m].mean(),
                tokens=s["tokens"][m].mean(),p95=tail(s["tokens"]),peak=int(s["tokens"][m].max()),
                extra_raw=group("extra")[m].mean(),extra_p95=tail(group("extra"))))
    for name,values in (("pairs",pairs),("secondary",secondary),("groups",groups),("tradeoffs",effects),
                        ("mixtures",mixtures),("bills",bill),("interaction",interactions)):
        emit(HERE/(stage+"-"+name+".csv"),values)
    print(stage,len(rows),"sources",len(pairs),"primary contrasts",len(jobs),"intervals")


if __name__=="__main__":
    diagnose(sys.argv[1])
