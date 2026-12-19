"""GPU scoring for the prespecified development validation. Does not read relevance labels."""
import hashlib, json, math, os, sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from common_gpu import load
from latechunk.group_encoding import encode_group_inputs, group_input
from latechunk.encoding import _local_window_bounds, _template_special_counts

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def window(key,ids,tokens,tokenizer,mode="local"):
    pos=ids.index(key)
    if mode=="left":
        ids=ids[max(0,pos-1):pos+1]
    if mode=="right":
        ids=ids[pos:pos+2]
    pos=ids.index(key)
    bounds=[]
    n=0
    for c in ids:
        bounds.append((n,n+len(tokens[c])))
        n=bounds[-1][1]
    radius={"raw":0,"local":1,"left":1,"right":1,"two":2,"three":3}[mode]
    a,b=_local_window_bounds(bounds,pos,radius,1024-sum(_template_special_counts(tokenizer)))
    use=[c for c,(i,j) in zip(ids,bounds) if i>=a and j<=b]
    u=group_input(tokenizer,[tokens[c] for c in use])
    ix=use.index(key)
    i,j=u.spans[ix]
    assert u.token_ids[i:j]==tokens[key] and (len(u.token_ids)<=1024 or len(use)==1)
    return u,ix

def rrf(seeds,ids,ctx):
    scale=27720
    a={k:i for i,k in enumerate(seeds,1)}
    ranked=sorted(ids,key=ctx.get,reverse=True)[:10]
    b={k:i for i,k in enumerate(ranked,1)}
    def priority(k):
        score=(2*scale//(1+a[k]) if k in a else 0)+(scale//(1+b[k]) if k in b else 0)
        return (-score,a.get(k,12),b.get(k,12))
    return sorted(a.keys()|b.keys(),key=priority)[:10]

def main():
    assert __debug__ and torch.cuda.is_available()
    model,meta,tok,Q,info=load("validation")
    cfg=meta["protocol"]
    assert next(model.model.parameters()).dtype==torch.float32
    order={k:i for i,k in enumerate(tok)}
    near=meta["neighborhoods"]
    wide=meta["wide"]
    rows=meta["rows"]
    assert len(rows)==cfg["count"]==7326 and cfg["primary"]==3
    assert _template_special_counts(model.tokenizer)==(1,1)
    output=Path("blocks")
    output.mkdir(exist_ok=True)
    info.update(protocol=cfg,script=digest(Path(__file__)),panel=os.environ["PANEL_HASH"],
                precision="fp32",device_memory=torch.cuda.get_device_properties(0).total_memory)
    def save(name,**data):
        path=output/(name+".npz")
        tmp=path.with_suffix(".part")
        with tmp.open("xb") as f:
            np.savez_compressed(f,**data)
        os.replace(tmp,path)
        print("CHECKPOINT",path,digest(path),flush=True)
    def select(seeds,k):
        return sorted({c for s in seeds[:k] for c in near[s]},key=order.__getitem__)
    def unit(c,mode):
        return window(c,wide[c] if mode in ("two","three") else near[c],tok,model.tokenizer,mode)
    cache={}
    def encode(keys,mode):
        # Reuse only candidate vectors within the same scoring condition for offline quality.
        # Timings below re-encode from scratch, ignoring this evaluation cache.
        missing=sorted({x for x in keys if (mode,x) not in cache},key=order.__getitem__)
        bins={24:[],12:[],6:[]}
        for c in missing:
            u,j=unit(c,mode)
            n=len(u.token_ids)
            bins[24 if n<=512 else 12 if n<=768 else 6].append((c,u,j))
        for bs,items in bins.items():
            for start in range(0,len(items),3072):
                part=items[start:start+3072]
                vs=encode_group_inputs(model,[u for _,u,_ in part],bs)
                for (c,u,j),v in zip(part,vs,strict=True):
                    cache[mode,c]=v[j].clone()
        return len(missing)
    def predict(i,keys,mode):
        return (torch.stack([cache[mode,c] for c in keys]) @ Q[i]).numpy()
    def chunk(prefix,begin,end,modes,k):
        path=output/(prefix+"%04d.npz"%begin)
        qids=[r[0] for r in rows[begin:end]]
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                assert z["qids"].tolist()==qids and z["panel"].item()==info["panel"] and z["script"].item()==info["script"]
            print("RESTORED",path,flush=True)
            return
        t=perf_counter()
        lists=[select(s,k) for _,_,s in rows[begin:end]]
        flat=[x for ids in lists for x in ids]
        result=dict(qids=qids,lengths=np.asarray(list(map(len,lists)),dtype=np.uint8),
                    order=hashlib.sha256(json.dumps(flat,separators=(",",":")).encode()).hexdigest(),
                    panel=info["panel"],script=info["script"])
        for mode in modes:
            n=encode(flat,mode)
            scores=np.concatenate([predict(i,keys,mode) for i,keys in enumerate(lists,begin)])
            assert np.isfinite(scores).all() and scores.dtype==np.float32
            result[mode]=scores
            print(prefix,end,mode,"unique",n,"elapsed",round(perf_counter()-t,1),flush=True)
        result["seconds"]=perf_counter()-t
        save(path.stem,**result)
    t0=perf_counter()
    step=cfg["shard"]
    for i in range(0,len(Q),step):
        chunk("main",i,min(len(Q),i+step),("raw","local"),10)
    info["main_seconds"]=perf_counter()-t0
    print("QUALITY COMPLETE",round(info["main_seconds"],1),flush=True)
    cache.clear()
    def timed(i,k):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t=perf_counter()
        seeds=rows[i][2]
        keys=select(seeds,k)
        works=[unit(c,"local") for c in keys]
        vectors=encode_group_inputs(model,[u for u,j in works],8)
        M=torch.stack([v[j] for v,(u,j) in zip(vectors,works,strict=True)])
        scores=(M@Q[i]).tolist()
        rank=rrf(seeds,keys,dict(zip(keys,scores)))
        torch.cuda.synchronize()
        dt=(perf_counter()-t)*1000
        assert len(rank)==10 and all(map(math.isfinite,scores))
        return (dt,torch.cuda.max_memory_allocated()/2**20,len(keys),sum(len(s) for s in {u.token_ids for u,j in works})),scores
    if not (output/"timing.npz").exists():
        ks=cfg["seed_counts"]
        for k in ks:
            timed(cfg["latency_subset"],k)
        indices=np.arange(cfg["latency_subset"])
        measurements=np.zeros((len(indices),len(ks),4))
        checks=[]
        rng=np.random.default_rng(0)
        for i in indices:
            by_k={}
            for j in rng.permutation(len(ks)):
                measurements[i,j],by_k[j]=timed(i,ks[j])
            for j in range(len(ks)):
                checks.extend(by_k[j])
            if (i+1)%16==0:
                print("TIMED",i+1,flush=True)
        save("timing",qids=[rows[i][0] for i in indices],ks=ks,values=measurements,scores=np.float32(checks),panel=info["panel"],script=info["script"])
    for i in range(0,cfg["radius_subset"],step):
        chunk("wide",i,min(cfg["radius_subset"],i+step),("left","right","two","three"),3)
    info["total_seconds"]=perf_counter()-t0
    save("done",metadata=json.dumps(info))
    print("FINISHED",len(Q),round(info["total_seconds"],1),flush=True)

if __name__=="__main__":
    main()
