"""Fixed follow-up to the MLDR train pilot. Does not import any model."""
import hashlib, json, sys, zipfile
from pathlib import Path
import numpy as np
from prepare import archive,baseline,around,DEV,ROOT,VAR,CAL,N,sha,HERE

DIR=DEV.parent/"mldr-neighbor-validation-20261218"
COUNT=7326
BLOCK=512
RAD=1024
TIMED=128
KS=(1,2,3,5,7,10)
RANGES=("left","right","two","three")
PROTOCOL=dict(count=COUNT,calibration=CAL,pilot=N,primary=3,seed_counts=KS,weights=[2,1],
              context_cap=1024,neighbors=1,shard=BLOCK,radius_subset=RAD,latency_subset=TIMED,
              ndcg_goal=.008,recall_goal=.015,margin=.003,latency_goal_ms=75,bootstrap=10000,seed=0)
def inputs():
    idx,loc,qs=archive()
    qs=qs[CAL+N:]
    assert len(qs)==COUNT
    ref=baseline("naive",idx,loc,qs_all(idx))
    return idx,loc,qs,ref

def qs_all(idx):
    return idx["queries"]

def candidates(seeds,near,order,k=10):
    return sorted({c for s in seeds[:k] for c in near[s]},key=order.__getitem__)

def pack():
    assert __debug__
    idx,loc,qs,ref=inputs()
    docs=idx["documents"]
    f=DEV/"document-tokens.npy"
    assert sha(f.read_bytes())==idx["token_file_sha256"]
    token=np.load(f,mmap_mode="r",allow_pickle=False)
    rows=[]
    near={}
    wide={}
    need=set()
    for i,q in enumerate(qs):
        key=q["query_id"]
        seeds=ref["per_query"][key]["ranking"]
        rows.append([key,q["text"],seeds])
        for j,s in enumerate(seeds):
            for c in around(s,loc,docs):
                near[c]=around(c,loc,docs)
                need.update(near[c])
                if i<RAD and j<3:
                    wide[c]=around(c,loc,docs,3)
                    need.update(wide[c])
    ids=sorted(need,key=loc.get)
    assert token.max()<65536 and token.min()>=0
    sizes=[]
    pieces=[]
    for c in ids:
        i,j=loc[c]
        d=docs[i]
        a,b=d["spans"][j]
        assert b>a and d["chunk_ids"][j]==c
        sizes.append(b-a)
        pieces.append(token[d["offset"]+a:d["offset"]+b])
    data=dict(split="train",mode="validation",encoder=ref["encoder"],rows=rows,
              ids=ids,sizes=sizes,neighborhoods={c:near[c] for c in ids if c in near},
              wide={c:wide[c] for c in ids if c in wide},protocol=PROTOCOL)
    DIR.mkdir(parents=True,exist_ok=True)
    file=DIR/"mldr-panel.zip"
    with zipfile.ZipFile(file,"x") as z:
        def put(k,v):
            z.writestr(zipfile.ZipInfo(k),v,compress_type=zipfile.ZIP_DEFLATED,compresslevel=3)
        put("input.json",json.dumps(data,separators=(",",":")).encode())
        put("tokens.bin",np.concatenate(pieces).astype("<u2").tobytes())
        for name in ["__init__","anchored","chunking","data","dependency","directional","encoding","group_encoding",
                     "retrieval","selective","sticky","study_data","study_experiment","study_refresh"]:
            path="latechunk/"+name+".py"
            put(path,(ROOT/path).read_bytes())
        put("common_gpu.py",(HERE/"common_gpu.py").read_bytes())
    manifest=dict(protocol=PROTOCOL,source=idx["source"],fingerprints=idx["fingerprints"],encoder=ref["encoder"],
                  ids=sha(json.dumps([q["query_id"] for q in qs]).encode()),sha256=sha(file.read_bytes()),
                  size=file.stat().st_size,unique_targets=len(near),total_candidates=sum(len(candidates(s,near,loc)) for _,_,s in rows))
    with (DIR/"protocol.json").open("x") as h:
        json.dump(manifest,h,indent=2)
    print(file,manifest["size"],manifest["sha256"],manifest["total_candidates"],len(near))

if __name__=="__main__":
    pack()
