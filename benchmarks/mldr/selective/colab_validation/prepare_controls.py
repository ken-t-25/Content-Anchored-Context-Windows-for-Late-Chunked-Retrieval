"""Source- and count-matched candidate controls and an independent update panel."""
from collections import defaultdict
import json, zipfile
import numpy as np
from validation_protocol import inputs,DEV,DIR,HERE,ROOT,RAD,sha,around
from validation_scores import token_window
def prepare():
    idx,loc,qs,ref=inputs()
    docs=idx["documents"]
    f=DEV/"document-tokens.npy"
    assert sha(f.read_bytes())==idx["token_file_sha256"]
    token=np.load(f,mmap_mode="r",allow_pickle=False)
    sizes={c:b-a for d in docs for c,(a,b) in zip(d["chunk_ids"],d["spans"],strict=True)}
    def size(c):
        return token_window(around(c,loc,docs),c,sizes)
    rows=[]
    need=set()
    near={}
    skipped=[]
    for q in qs[:RAD]:
        key=q["query_id"]
        a=ref["per_query"][key]["ranking"]
        actual={c for s in a[:3] for c in around(s,loc,docs)}
        keep=actual&set(a)
        alt=set(keep)
        excluded=actual|set(a)
        for c in sorted(actual-set(a),key=loc.get):
            choices=[j for j in docs[loc[c][0]]["chunk_ids"] if j not in excluded|alt]
            if not choices:
                break
            candidates=sorted(choices,key=lambda j:abs(size(c)-size(j)))[:3]
            other=min(candidates,key=lambda j:sha(("fixed-random-v1/"+key+"/"+c+"/"+j).encode()))
            alt.add(other)
        if len(alt)!=len(actual):
            skipped.append(key)
            continue
        assert sorted(loc[x][0] for x in alt)==sorted(loc[x][0] for x in actual)
        assert alt&set(a)==keep and actual&alt==keep
        rows.append([key,q["text"],sorted(alt,key=loc.get)])
        for c in alt:
            near[c]=around(c,loc,docs)
            need.update(near[c])
    # Disjoint from the matched controls. Exact length replacement and insertion from other sources.
    selected=[q["source_doc_id"] for q in qs[RAD:RAD+60]]
    doc_ids={d["doc_id"]:d["chunk_ids"] for d in docs}
    edits=[]
    by_size=defaultdict(list)
    for d in docs:
        if d["doc_id"] not in selected:
            for c in d["chunk_ids"]:
                by_size[sizes[c]].append(c)
    for doc in selected:
        ids=doc_ids[doc]
        need.update(ids)
        history=[]
        for pos in (0,len(ids)//2,len(ids)-1):
            n=sizes[ids[pos]]
            available=by_size[min(by_size,key=lambda j:abs(n-j))]
            rep=available[0]
            ins=available[-1]
            if ins==rep:
                ins=by_size[150][0]
            history.append([pos,rep,ins])
            need.update((rep,ins))
        edits.append([doc,ids,history])
    keys={c for _,ids,history in edits for c in ids+[k for _,a,b in history for k in [a,b]]}
    src=DEV.parent/"mldr-smoke/mldr-train-source.json"
    assert sha(src.read_bytes())==idx["identity"]["source_file_sha256"]
    train=json.loads(src.read_bytes())
    assert train["split"]==train["source"]["split"]=="train"
    texts={c["id"]:c["text"] for d in train["documents"] for c in d["chunks"] if c["id"] in keys}
    assert len(texts)==len(keys)
    ids=sorted(need,key=loc.get)
    pieces=[]
    for c in ids:
        i,j=loc[c]
        d=docs[i]
        a,b=d["spans"][j]
        pieces.append(token[d["offset"]+a:d["offset"]+b])
    data=dict(split="train",mode="controls",encoder=ref["encoder"],rows=rows,
              ids=ids,sizes=list(map(len,pieces)),neighborhoods={c:near[c] for c in ids if c in near},
              edits=edits,texts=texts,excluded=skipped)
    out=DIR/"mldr-controls.zip"
    with zipfile.ZipFile(out,"x") as z:
        def put(k,v):
            z.writestr(zipfile.ZipInfo(k),v,compress_type=zipfile.ZIP_DEFLATED,compresslevel=4)
        put("input.json",json.dumps(data,separators=(",",":")).encode())
        put("tokens.bin",np.concatenate(pieces).astype("<u2").tobytes())
        with zipfile.ZipFile(DIR/"mldr-panel.zip") as base:
            for path in base.namelist():
                if path.endswith(".py"):
                    put(path,base.read(path))
        for n in ("validation_gpu.py","controls_gpu.py"):
            put(n,(HERE/n).read_bytes())
    print(len(rows),"eligible",len(skipped),"excluded",len(edits),"update sources",out.stat().st_size,sha(out.read_bytes()))

if __name__=="__main__":
    prepare()
