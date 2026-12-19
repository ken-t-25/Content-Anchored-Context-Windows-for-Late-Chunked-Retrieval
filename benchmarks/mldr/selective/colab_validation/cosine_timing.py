import torch, numpy as np, json, hashlib
from time import perf_counter
from pathlib import Path
from common_gpu import load,base_vectors
from validation_gpu import window,rrf,encode_group_inputs
model,meta,tok,Q,info=load('validation')
rows=meta['rows'][:128]
near=meta['neighborhoods']
order={c:i for i,c in enumerate(tok)}
def keys(a,k):
    seeds=a[:k]
    expand={c for s in seeds for c in near[s]}
    return sorted(expand|set(a),key=order.get)
flat=[c for _,_,a in rows for c in keys(a,10)]
ind=base_vectors(model,tok,sorted(set(flat),key=order.get),info)
assert next(model.model.parameters()).dtype==torch.float32
with np.load('blocks/main0000.npz',allow_pickle=False) as f:
    assert list(f['qids'][:128])==[row[0] for row in rows]
    assert list(f['lengths'][:128])==[len(keys(a,10)) for _,_,a in rows]
    raw=f['raw'][:len(flat)].tolist()
    local=f['local'][:len(flat)].tolist()
    panel=str(f['panel'].item())
err=[]
checks=[]
measure=[]
offset=0
rng=np.random.default_rng(0)
ks=[0,1,3,10]
def timing(i,k):
    a=rows[i][2]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t=perf_counter()
    ids=keys(a,k)
    works=[window(c,near[c],tok,model.tokenizer) for c in ids]
    vectors=encode_group_inputs(model,[u for u,j in works],8)
    context=torch.stack([v[j] for v,(u,j) in zip(vectors,works,strict=True)])
    raw_vec=torch.stack([ind[c] for c in ids])
    s=(raw_vec@Q[i]).tolist()
    h=(context@Q[i]).tolist()
    vals={c:2*x+y for c,x,y in zip(ids,s,h,strict=True)}
    top=sorted(ids,key=vals.get,reverse=True)[:10]
    torch.cuda.synchronize()
    dt=1000*(perf_counter()-t)
    return dt,ids,top,vals,sum(len(z) for z in {u.token_ids for u,j in works}),torch.cuda.max_memory_allocated()/2**20
for k in ks:timing(0,k)
for i,(qid,_,a) in enumerate(rows):
    prev={}
    for c in keys(a,10):
        prev[c]=2*raw[offset]+local[offset]
        offset+=1
    for ix in rng.permutation(len(ks)):
        k=ks[ix]
        dt,ids,top,vals,tokens,mem=timing(i,k)
        e=max(abs(prev[c]-vals[c]) for c in ids)
        assert e<1e-4 and np.isfinite(dt) and dt>0
        measure.append([qid,k,dt,len(ids),tokens,mem,e,top!=sorted(ids,key=prev.get,reverse=True)[:10],top])
    if (i+1)%32==0:print('SECONDARY TIMED',i+1,flush=True)
assert len(flat)==offset
info.update(panel=panel,script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
with Path('cosine_latency.npz').open('xb') as f:
    np.savez_compressed(f,data=json.dumps(dict(info=info,rows=measure),allow_nan=False))
