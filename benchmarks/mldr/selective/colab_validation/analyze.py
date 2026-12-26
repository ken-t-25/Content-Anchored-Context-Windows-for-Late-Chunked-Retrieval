"""Score the frozen GPU scores and saved top tens. No retrieval or inference."""
from collections import defaultdict
import csv
import io
import json
from math import lcm
from pathlib import Path
import sys
import numpy as np

from prepare import CAL, N, OUT, ROOT, archive, around, baseline, read
sys.path.insert(0, str(ROOT))
from latechunk.retrieval import ndcg_at_k, recall_at_k

SCALE=lcm(*range(2,12))
REPS=10000

def merge(ind,ctx):
    """Rank constant 1, weights 2:1, exact ties prefer independent then context."""
    a={k:i for i,k in enumerate(ind,1)}
    b={k:i for i,k in enumerate(ctx,1)}
    def priority(k):
        s=(2*SCALE//(1+a[k]) if k in a else 0)+(SCALE//(1+b[k]) if k in b else 0)
        return (-s,a.get(k,12),b.get(k,12))
    return sorted(a.keys()|b.keys(),key=priority)[:10]

def measure(q,rank):
    assert len(rank)==len(set(rank))==10
    rel=q["relevance"]
    return [ndcg_at_k(rank,rel,10),recall_at_k(rank,rel,10),int(rank[0] in rel)]

def paired(data,reps=REPS):
    # One query per source is checked by archive(). A source draw is a query draw here.
    rng=np.random.default_rng(0)
    values=np.empty((reps,data.shape[1]))
    for i in range(0,reps,50):
        size=min(50,reps-i)
        ids=rng.integers(0,len(data),(size,len(data)))
        for j in range(data.shape[1]):
            values[i:i+size,j]=data[:,j][ids].mean(axis=1)
    return np.quantile(values,[.025,.975],axis=0).T

def save(out,file,rows):
    b=io.StringIO()
    w=csv.DictWriter(b,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path=out/file
    contents=b.getvalue().encode()
    if path.exists():
        assert path.read_bytes()==contents, path
    else:
        with path.open("xb") as f:
            f.write(contents)

def assess(panels,live):
    metrics=[]
    parts=[]
    pairs=[]
    for panel,data in panels.items():
        ref=np.array(data["independent"])
        active=live[:len(ref)]
        contrasts={}
        for name,rows in data.items():
            M=np.array(rows)
            assert M.shape==ref.shape
            diff=M-ref
            key=(name,"independent")
            contrasts[key]=diff[:,0]
            if name.endswith("_gate"):
                contrasts[name,name[:-5]]=M[:,0]-np.array(data[name[:-5]])[:,0]
            n,r,h=M.mean(axis=0)
            metrics.append(dict(panel=panel,method=name,n=len(M),active=int(active.sum()) if name.endswith("_gate") else (0 if name=="independent" else len(M)),
                     ndcg10=n,recall10=r,hit1=h,delta=diff[:,0].mean(),improved=int((diff[:,0]>0).sum()),
                     worsened=int((diff[:,0]<0).sum()),rescued=int((diff[:,1]>0).sum()),lost=int((diff[:,1]<0).sum())))
            for flag,mask in [("trigger",active),("skip",~active)]:
                parts.append(dict(panel=panel,method=name,condition=flag,n=int(mask.sum()),
                                  independent=ref[mask,0].mean(),ndcg10=M[mask,0].mean(),delta=diff[mask,0].mean(),
                                  recall10=M[mask,1].mean(),hit1=M[mask,2].mean()))
        samples=np.stack(list(contrasts.values()),axis=1)
        for (a,b),(lo,hi) in zip(contrasts,paired(samples),strict=True):
            pairs.append(dict(panel=panel,method=a,reference=b,delta=contrasts[a,b].mean(),
                              lo=lo,hi=hi,reps=REPS,seed=0))
    return metrics,parts,pairs

def run(with_neighbors):
    assert __debug__
    idx,loc,qs=archive()
    base=baseline("naive",idx,loc,qs)
    others={s:baseline(k,idx,loc,qs) for s,k in [
        ("local","local_contextual-cap1024"),("anchor","content_anchored-cap4096-k8-prefix0")]}
    g=json.loads((OUT/"gaps/gaps.json").read_bytes())
    assert all(x["encoder"]==base["encoder"] for x in [g["info"],*others.values()])
    assert g["info"]["split"]=="train" and g["info"]["runtime"]["device"]=="cuda"
    assert list(g["rows"])==[q["query_id"] for q in qs]
    margins=np.array([a-b for _,a,b in g["rows"].values()])
    assert np.isfinite(margins).all() and margins.min()>=-1e-4
    cut=np.quantile(margins[:CAL],.25)
    live=margins[CAL:]<=cut
    assert abs(cut-g["info"]["threshold"])<1e-12 and live.sum()==g["info"]["active"]
    blocks={}
    out=OUT/("evaluation" if with_neighbors else "replay")
    out.mkdir(exist_ok=True)
    if with_neighbors:
        runinfo=json.loads((OUT/"neighbors/run.json").read_bytes())
        assert runinfo["queries"]==N and runinfo["encoder"]==base["encoder"]
        assert runinfo["split"]=="train" and runinfo["runtime"]["device"]=="cuda"
        for path in sorted((OUT/"neighbors").glob("block-*.json")):
            block=json.loads(path.read_bytes())
            assert not blocks.keys()&block.keys()
            blocks.update(block)
        assert list(blocks)==[q["query_id"] for q in qs[CAL:CAL+N]]
    panels={"dev":defaultdict(list),"sample":defaultdict(list)}
    perquery=[]
    costs=[]
    for i,q in enumerate(qs):
        qid=q["query_id"]
        row=base["per_query"][qid]
        a=row["ranking"]
        seeds,s1,s2=g["rows"][qid]
        assert seeds==a[:2]
        ref=measure(q,a)
        assert abs(ref[0]-row["ndcg@10"])<1e-12 and ref[1]==row["recall@10"]
        if i<CAL:
            continue
        active=bool(live[i-CAL])
        sample=i<CAL+N
        vals={"independent":ref}
        for method,archive_data in others.items():
            r=archive_data["per_query"][qid]
            ctx=r["ranking"]
            vals[method]=measure(q,ctx)
            assert abs(vals[method][0]-r["ndcg@10"])<1e-12 and vals[method][1]==r["recall@10"]
            name=method+"_fusion"
            vals[name]=measure(q,merge(a,ctx))
            vals[name+"_gate"]=vals[name] if active else ref
        for h,m in vals.items():
            panels["dev"][h].append(m)
        if sample and with_neighbors:
            b=blocks[qid]
            cand=sorted({j for k in a for j in around(k,loc,idx["documents"])},key=loc.get)
            assert b["seeds"]==a and cand==b["candidates"] and b["max_error"]<=1e-4
            assert all(abs(b["raw"][key]-old)<1e-4 for key,old in zip(seeds,[s1,s2]))
            for method,field in [("local","contextual"),("directional","directional")]:
                assert sorted(cand,key=b[field].get,reverse=True)[:10]==b["methods"][method]
            for method,t in b["methods"].items():
                assert set(t)<=set(cand)
                vals["hop_"+method]=measure(q,t)
            vals["hop_fusion"]=measure(q,merge(a,b["methods"]["local"]))
            for method in ("hop_fusion","hop_directional"):
                vals[method+"_gate"]=vals[method] if active else ref
            costs.append(dict(qid=qid,active=int(active),candidates=len(cand),
                   candidate_hit=int(any(k in q["relevance"] for k in cand)),order_diff=int(a!=b["reconstructed"]),
                   set_diff=int(set(a)!=set(b["reconstructed"])),
                   **{k:b[k] for k in ("max_error","edges","skipped","pair_tokens","local_tokens","local_windows","pair_s","local_s")}))
        if sample:
            for h,m in vals.items():
                panels["sample"][h].append(m)
        perquery.append(dict(qid=qid,source=q["source_doc_id"],gap=s1-s2,active=int(active),sample=int(sample),
                             **{h:v[0] for h,v in vals.items()}))
    assert len(panels["sample"]["independent"])==N
    metrics,parts,pairs=assess(panels,live)
    for f,rows in [("metrics.csv",metrics),("trigger.csv",parts),("bootstrap.csv",pairs),("per_query_ndcg.csv",perquery),("work.csv",costs)]:
        if rows:
            save(out,f,rows)
    for m,p in zip(metrics,[p for p in pairs if p["reference"]=="independent"],strict=True):
        print(m["panel"],m["method"],m["active"],*(round(float(x),6) for x in
             [m["ndcg10"],m["recall10"],m["hit1"],m["delta"],p["lo"],p["hi"]]),m["rescued"],m["lost"])

if __name__=="__main__":
    run("--neighbors" in sys.argv)
