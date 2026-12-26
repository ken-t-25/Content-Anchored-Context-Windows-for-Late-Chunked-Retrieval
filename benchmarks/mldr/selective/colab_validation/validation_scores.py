"""Paired offline analysis for 7326 scored train queries plus the nested radius sample."""
from collections import defaultdict
from pathlib import Path
from math import lcm
import json, zipfile
import numpy as np
from prepare import DIGEST,sha,baseline,around,OUT
from validation_protocol import DIR,HERE,COUNT,BLOCK,RAD,KS,RANGES,TIMED,PROTOCOL,candidates,inputs
from analyze import save,measure,merge

DIGEST["late"]="2333dd9cf45738cf43f452223b1de2d16acfb1a740f68b9a8b3c98477dffc5a4"
DEST=DIR/"evaluation"
S=lcm(*range(2,12))
WEIGHTS=((1,0),(4,1),(3,1),(2,1),(1,1),(1,2),(0,1))
def fusion(a,b,x,y):
    if x==0:
        return b[:10]
    if y==0:
        return a[:10]
    r={c:i for i,c in enumerate(a,1)}
    t={c:i for i,c in enumerate(b[:10],1)}
    def order(c):
        v=(x*S//(r[c]+1) if c in r else 0)+(y*S//(t[c]+1) if c in t else 0)
        return -v,r.get(c,12),t.get(c,12)
    return sorted(r.keys()|t.keys(),key=order)[:10]

def rank(keys,d):
    return sorted(keys,key=d.get,reverse=True)[:10]

def borrow(a,near,raw,k):
    # One step with no propagation. The donor keeps its original independent score.
    d=raw.copy()
    for s in a[:k]:
        for c in near[s]:
            d[c]=max(d[c],raw[c]+.5*max(0,raw[s]-raw[c]))
    return d

def score_mix(keys,raw,ctx,z):
    v=np.array([[raw[c],ctx[c]] for c in keys],dtype=float)
    if z:
        v=(v-v.mean(axis=0))/np.maximum(v.std(axis=0),1e-12)
    return rank(keys,dict(zip(keys,2*v[:,0]+v[:,1])))

def window_members(keys,c,lengths,mode="local"):
    # Independent audit of the project's nearest-first, left-before-right span selection.
    i=keys.index(c)
    if mode=="raw":
        return [c],lengths[c]+2
    left,right=i,i
    n=lengths[c]+2
    for d in range(1,1+dict(local=1,left=1,right=1,two=2,three=3)[mode]):
        previous=n
        if mode!="right" and i-d==left-1 and i-d>=0 and n+lengths[keys[i-d]]<=1024:
            left-=1
            n+=lengths[keys[left]]
        if mode!="left" and i+d==right+1 and i+d<len(keys) and n+lengths[keys[i+d]]<=1024:
            right+=1
            n+=lengths[keys[right]]
        if n==previous:
            break
    return keys[left:right+1],n

def token_window(keys,c,lengths,mode="local"):
    return window_members(keys,c,lengths,mode)[1]

def unique_cost(ids, signatures, lengths):
    """The encoder deduplicates identical input token IDs within one request."""
    by_window={signatures[c]:lengths[c] for c in ids}
    return len(by_window),sum(by_window.values())

def local_costs(panel):
    with zipfile.ZipFile(DIR/"mldr-panel.zip") as z:
        tokens=z.read("tokens.bin")
    pieces={}
    offset=0
    size=dict(zip(panel["ids"],panel["sizes"],strict=True))
    for c,n in size.items():
        pieces[c]=tokens[offset:offset+n*2]
        offset+=n*2
    assert offset==len(tokens)
    signatures={}
    lengths={}
    for target,group in panel["neighborhoods"].items():
        keys,n=window_members(group,target,size)
        seq=b"".join(pieces[c] for c in keys)
        assert n==2+len(seq)//2<=1024
        signatures[target]=sha(seq)
        lengths[target]=n
    return signatures,lengths

def load_data():
    idx,loc,qs,naive=inputs()
    md=json.loads((DIR/"protocol.json").read_bytes())
    assert md["ids"]==sha(json.dumps([q["query_id"] for q in qs]).encode())
    assert md["sha256"]==sha((DIR/"mldr-panel.zip").read_bytes())
    with zipfile.ZipFile(DIR/"mldr-panel.zip") as z:
        panel=json.loads(z.read("input.json"))
    assert panel["protocol"]==json.loads(json.dumps(PROTOCOL)) and panel["split"]=="train"
    assert len(panel["rows"])==len(qs)==COUNT
    assert panel["encoder"]==naive["encoder"]
    near=panel["neighborhoods"]
    for c,v in near.items():
        assert v==around(c,loc,idx["documents"])
    for c,v in panel["wide"].items():
        assert v==around(c,loc,idx["documents"],3)
    for q,(key,txt,seeds) in zip(qs,panel["rows"],strict=True):
        assert q["query_id"]==key and txt==q["text"] and seeds==naive["per_query"][key]["ranking"]
    return idx,loc,qs,naive,md,panel

def unpack(panel,loc,prefix,i,required=True):
    p=DIR/"blocks"/f"{prefix}{i:04d}.npz"
    if not p.is_file() and not required:
        return []
    end=min(i+BLOCK,COUNT if prefix=="main" else RAD)
    with np.load(p,allow_pickle=False) as x:
        assert x["panel"].item()==json.loads((DIR/"protocol.json").read_bytes())["sha256"]
        assert x["script"].item()==sha((HERE/"validation_gpu.py").read_bytes())
        rows=panel["rows"][i:end]
        assert x["qids"].tolist()==[r[0] for r in rows]
        lists=[candidates(a,panel["neighborhoods"],loc,10 if prefix=="main" else 3) for _,_,a in rows]
        assert list(map(len,lists))==x["lengths"].tolist()
        flat=[c for group in lists for c in group]
        assert x["order"].item()==sha(json.dumps(flat,separators=(",",":")).encode())
        arrays={name:x[name] for name in (("raw","local") if prefix=="main" else RANGES)}
        assert all(len(v)==len(flat) and np.isfinite(v).all() and abs(v).max()<1.001 for v in arrays.values())
        pos=0
        output=[]
        for keys in lists:
            output.append({name:dict(zip(keys,v[pos:pos+len(keys)].tolist(),strict=True)) for name,v in arrays.items()})
            pos+=len(keys)
        return output

def compare(q,a,near,loc,raw,context,lengths):
    ref=measure(q,a)
    methods={"independent":ref}
    work={}
    allkeys=list(raw)
    ctxall=rank(allkeys,context)
    def add(name,ids):
        methods[name]=measure(q,ids)
    for k in KS:
        keys=candidates(a,near,loc,k)
        local=rank(keys,context)
        add("k"+str(k),merge(a,local))
        work[k]=(len(keys),sum(lengths[c] for c in keys),int(any(c in q["relevance"] for c in set(keys)|set(a))))
        if k in (3,5,10):
            add("raw"+str(k),merge(a,rank(keys,raw)))
            add("borrow"+str(k),merge(a,rank(keys,borrow(a,near,raw,k))))
            add("noexpand"+str(k),merge(a,rank(sorted(a[:k],key=loc.get),context)))
            add("allseeds"+str(k),merge(a,rank(sorted(set(a)|set(keys),key=loc.get),context)))
    add("ctx_fixed10",rank(sorted(a,key=loc.get),context))
    add("ctx_expanded",ctxall)
    add("score_cosine",score_mix(allkeys,raw,context,False))
    add("score_z",score_mix(allkeys,raw,context,True))
    for x,y in WEIGHTS:
        add(f"rrf_{x}_{y}",fusion(a,ctxall,x,y))
    assert methods["rrf_2_1"]==methods["k10"]
    return methods,work
