"""One-hop reranking from fixed full-corpus seeds. No gold IDs or contextual index."""
import json
from pathlib import Path
from time import perf_counter
import torch
from common_gpu import load,base_vectors,write
from latechunk.anchored import AnchoredChunk
from latechunk.directional import one_hop,directional_gain
from latechunk.group_encoding import group_input, encode_group_inputs
from latechunk.study_refresh import build_stateless_units

CAP=1024
BS=8
SHARD=64

def rerank(seeds,q,order,near,model,tok,base):
    adjacent={s:[j for j in near[s] if j!=s] for s in seeds}
    cand,edges=one_hop(seeds,order,adjacent)
    score=dict(zip(cand,(torch.stack([base[k] for k in cand])@q).tolist(),strict=True))
    rebuilt=sorted(cand,key=score.get,reverse=True)[:10]
    max_error=max(abs(score[a]-score[b]) for a,b in zip(seeds,rebuilt,strict=True))
    assert max_error<=1e-4, (seeds,rebuilt,max_error)
    # The inherited full-index order stays authoritative, including ties.
    t=perf_counter()
    units={}
    for e in edges:
        u=group_input(model.tokenizer,[tok[c] for c in e])
        if len(u.token_ids)<=CAP:
            units[e]=u
    vectors=encode_group_inputs(model,list(units.values()),BS)
    direct=score.copy()
    positive=score.copy()
    joint={}
    for e,emb in zip(units,vectors,strict=True):
        pair=dict(zip(e,(emb@q).tolist(),strict=True))
        for a,b in edges[e]:
            da,db=pair[a]-score[a],pair[b]-score[b]
            direct[b]=max(direct[b],score[b]+directional_gain(da,db))
            positive[b]=max(positive[b],pair[b])
            joint[b]=max(joint.get(b,-float("inf")),pair[b])
    def rank(values):
        return sorted(cand,key=values.get,reverse=True)[:10]
    methods=dict(directional=rank(direct),positive_gain=rank(positive),joint=rank(score|joint))
    pair_s=perf_counter()-t
    t=perf_counter()
    # The full radius-one window of every expanded candidate is present.
    local=[]
    for c in cand:
        parts=[AnchoredChunk(x,"",tok[x]) for x in near[c]]
        window,index=build_stateless_units(model,parts,method="local_contextual",token_cap=CAP,local_radius=1)[c]
        i,j=window.spans[index]
        assert window.token_ids[i:j]==tok[c]
        local.append((window,index))
    outputs=encode_group_inputs(model,[w for w,_ in local],BS)
    M=torch.stack([v[i] for v,(_,i) in zip(outputs,local,strict=True)])
    other=dict(zip(cand,(M@q).tolist(),strict=True))
    methods["local"]=rank(other)
    local_s=perf_counter()-t
    return dict(seeds=seeds,candidates=cand,reconstructed=rebuilt,max_error=max_error,
                methods=methods,raw=score,contextual=other,directional=direct,
                edges=len(edges),skipped=len(edges)-len(units),pair_s=pair_s,local_s=local_s,
                pair_tokens=sum(map(len,{u.token_ids for u in units.values()})),
                local_tokens=sum(map(len,{u.token_ids for u,_ in local})),
                local_windows=len({u.token_ids for u,_ in local}))

def main():
    start=perf_counter()
    model,meta,tok,Q,info=load("neighbors")
    near=meta["neighborhoods"]
    order={k:i for i,k in enumerate(tok)}
    assert len(Q)==1024 and all(k in v and 1<=len(v)<=3 for k,v in near.items())
    assert set(near)=={x for _,_,seeds in meta["rows"] for k in seeds for x in near[k]}
    info.update(cap=CAP,batch=BS,shard=SHARD)
    base=base_vectors(model,tok,list(near),info)
    for first in range(0,len(Q),SHARD):
        name="block-%04d"%first
        rows={}
        data=meta["rows"][first:first+SHARD]
        if Path(name+".json").exists():
            prev=json.loads(Path(name+".json").read_bytes())
            assert list(prev)==[row[0] for row in data] and all(prev[k]["seeds"]==s for k,_,s in data)
            continue
        for i,(qid,_,seeds) in enumerate(data,first):
            rows[qid]=rerank(seeds,Q[i],order,near,model,tok,base)
            if (i+1)%16==0:
                print("Reranked",i+1,"/",len(Q),round(perf_counter()-start,2),"s",flush=True)
        write(name,rows)
        if first+SHARD==len(Q)//2:
            print("HALFWAY",first+SHARD,flush=True)
    info["elapsed_s"]=perf_counter()-start
    write("run",info)
    print("Complete",len(Q),round(info["elapsed_s"],2),flush=True)

if __name__=="__main__":
    main()
