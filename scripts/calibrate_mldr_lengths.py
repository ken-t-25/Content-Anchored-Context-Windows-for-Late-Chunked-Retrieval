"""Phase 3A. Freeze control settings using MLDR train lengths and text hashes only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from bisect import bisect_right, bisect_left
from pathlib import Path
from itertools import accumulate

import numpy as np

CAPS = (4096, 1024, 2048)
SEEDS = (0, 1, 2)
K = 8


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != value:
            raise ValueError(f"Conflicting output at {path}")
    else:
        with path.open("xb") as f:
            f.write(value)


def write_table(path, rows):
    buffer = io.StringIO()
    w = csv.DictWriter(buffer, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    save(path,buffer.getvalue().encode())


def coin(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(),"big") % K == 0


def boundaries(lengths, flags, cap, every=None):
    """Return exclusive chunk ends. Cap overflow closes the preceding group."""
    if len(lengths) != len(flags) or not lengths or cap < 3 or (every is not None and every < 1):
        raise ValueError("Invalid layout")
    ends = []
    width = count = 0
    for i, (n, flag) in enumerate(zip(lengths, flags, strict=True)):
        if not 0 < n <= 8190:
            raise ValueError("Invalid or oversized input")
        if count and width + n > cap-2:
            ends.append(i)
            width = count = 0
        width += n
        count += 1
        if flag or count == every:
            ends.append(i+1)
            width = count = 0
    if count:
        ends.append(len(lengths))
    return ends


def flags_for(doc, kind, seed, anchors, count):
    if kind == "fixed":
        return [False]*count
    if kind == "ordinal":
        return [coin(f"phase3/{seed}/{doc}/{j}") for j in range(count)]
    if kind == "replay":
        return (list(anchors)+[False]*count)[:count]
    if kind == "anchored" and len(anchors) == count:
        return anchors
    raise ValueError(kind)


def layout(lengths, flags, spec):
    """Input length incl specials, number of chunks touched, owned target tokens."""
    cap = spec["cap"]
    sums = [0,*accumulate(lengths)]
    if spec["kind"] == "long_late":
        width = cap-2
        overlap = spec["overlap"]
        if not 0 <= overlap < width or max(lengths)>8190:
            raise ValueError("Invalid window or oversized document chunk")
        if max(lengths)>width:
            for regular,n in runs(lengths,width):
                if regular:
                    yield from layout(regular,[],spec)
                else:
                    yield (n+2,1,n)
            return
        start = owned = 0
        while owned < sums[-1]:
            end = min(start+width,sums[-1])
            yield (end-start+2,bisect_left(sums,end)-bisect_right(sums,start)+1,end-owned)
            owned,start = end,end-overlap
    else:
        prev = 0
        for end in boundaries(lengths,flags,cap,spec.get("every")):
            n = sums[end]-sums[prev]
            yield (n+2,end-prev,n)
            prev = end


def stats(docs, spec):
    rows = []
    for doc,sizes,anchors in docs:
        kind = spec["kind"]
        mask = [] if kind=="long_late" else flags_for(doc,kind,spec.get("seed"),anchors,len(sizes))
        rows.extend(layout(sizes,mask,spec))
    lengths,counts,owned = np.array(rows,dtype=np.int64).T
    assert owned.sum()==sum(sum(x) for _,x,_ in docs)
    return dict(groups=len(rows),mean=float(lengths.mean()),p10=float(np.quantile(lengths,.1)),
                median=float(np.median(lengths)),p90=float(np.quantile(lengths,.90)),
                p95=float(np.quantile(lengths,.95)),maximum=int(lengths.max()),
                chunks_per_input=float(counts.mean()),target_context=float(np.average(lengths,weights=owned)),
                input_tokens=int(lengths.sum()),target_tokens=int(owned.sum()))


def runs(lengths, width):
    part=[]
    for n in lengths:
        if n > width:
            if part:
                yield part,0
                part=[]
            yield [],n
        else:
            part.append(n)
    if part:
        yield part,0


def ll_grid(doc_sizes, smallest, largest):
    """First window owns the overlap. Fit mean input length and owned-token-weighted length separately."""
    totals=np.array([sum(s) for s in doc_sizes])
    maxima=np.array([max(s) for s in doc_sizes])
    for cap in range(math.ceil(smallest/8)*8, largest+1,8):
        width = cap-2
        overlap = cap//8
        parts,standalone=[],[]
        for i in np.flatnonzero(maxima>width):
            for regular,n in runs(doc_sizes[i],width):
                if regular:
                    parts.append(sum(regular))
                else:
                    standalone.append(n)
        body_tokens=np.append(totals[maxima<=width],np.array(parts,dtype=np.int64))
        previous = (np.maximum(0,body_tokens-width)+width-overlap-1)//(width-overlap)
        last = body_tokens-previous*(width-overlap)
        assert (last>0).all() and (last<=width).all()
        owned = last-(previous>0)*overlap
        context=((body_tokens-owned)*cap+owned*(last+2)).sum()+sum(n*(n+2) for n in standalone)
        inputs=(previous*cap+last+2).sum()+sum(n+2 for n in standalone)
        yield dict(cap=cap,overlap=overlap,mean=float(inputs/((previous+1).sum()+len(standalone))),
                   target_context=float(context/totals.sum()),oversize_singletons=len(standalone))


def train(index,source,frozen):
    assert index["split"]=="train" and index["source"]["split"]=="train"
    assert index["fingerprints"]==frozen["development_fingerprints"]
    assert sha(source.read_bytes())==index["identity"]["source_file_sha256"]
    data=json.loads(source.read_bytes())
    assert data["source"]==index["source"] and data["split"]=="train"
    by_doc={d["id"]:d for d in data["documents"]}
    docs=[]
    for d in index["documents"]:
        chunks=sorted(by_doc[d["doc_id"]]["chunks"],key=lambda c:int(c["id"].rsplit("_",1)[1]))
        assert d["chunk_ids"]==[c["id"] for c in chunks]
        sizes=[b-a for a,b in d["spans"]]
        assert sum(sizes)+2==d["wrapped_tokens"] and len(sizes)==len(chunks)
        docs.append((d["doc_id"],sizes,[coin(c["text"]) for c in chunks]))
    assert len(docs)==8606 and sum(len(d[1]) for d in docs)==219987
    return docs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("index","source","frozen","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    args=p.parse_args()
    idx=json.loads(args.index.read_bytes())
    frozen=json.loads(args.frozen.read_bytes())
    cfg=frozen["policy_configs"]["content_anchored"]
    assert cfg["anchor_k"]==K and cfg["context_cap"]==4096 and not cfg["anchor_prefix"]
    docs=train(idx,args.source,frozen)
    grid=list(ll_grid([s for _,s,_ in docs],min(CAPS)//2,max(CAPS)))
    plan=dict(train_index_sha256=sha(args.index.read_bytes()),train_identity=idx["identity"],
              train_fingerprints=idx["fingerprints"],documents=len(docs),chunks=sum(len(s) for _,s,_ in docs),
              primary=4096,anchor_k=K,seeds=SEEDS,overlap_fraction=0.125,
              fitting="Minimize absolute training mean or target-token-weighted context error. Fixed count minimizes the sum of relative errors in input length and chunks per group. Break ties toward smaller settings.",
              variants={})
    profile=[]
    candidates=[]
    for cap in CAPS:
        base={"kind":"anchored","cap":cap}
        goal=stats(docs,base)
        trials=[]
        for count in range(1,21):
            spec=dict(kind="fixed",cap=cap,every=count)
            values=stats(docs,spec)
            score=sum(abs(values[k]/goal[k]-1) for k in ("mean","chunks_per_input"))
            candidates.append(dict(target=cap,**spec,score=score,**values))
            trials.append((score,count))
        chosen={"anchored":base,"replay":dict(kind="replay",cap=cap),
                "fixed":dict(kind="fixed",cap=cap,every=min(trials)[1])}
        for k in ("mean","target_context"):
            match=min((v for v in grid if v["cap"]<=cap),key=lambda v:abs(v[k]-goal[k]))
            chosen["ll_"+k]=dict(kind="long_late",cap=match["cap"],overlap=match["overlap"])
        for seed in SEEDS:
            chosen[f"random_{seed}"]=dict(kind="ordinal",cap=cap,seed=seed)
        for name,spec in chosen.items():
            key=f"{cap}_{name}"
            values=stats(docs,spec)
            if name.startswith("ll_"):
                g=next(x for x in grid if x["cap"]==spec["cap"])
                assert all(abs(values[k]-g[k])<1e-7 for k in ("mean","target_context"))
            plan["variants"][key]=dict(target=cap,arm=name,**spec)
            profile.append(dict(key=key,**spec,**values))
            print(key,spec,round(values["mean"],1),round(values["target_context"],1),flush=True)
    write_table(args.out/"dev_lengths.csv",profile)
    write_table(args.out/"ll_grid.csv",grid)
    write_table(args.out/"fixed_grid.csv",candidates)
    save(args.out/"frozen.json",encoded(plan))
    print("Frozen SHA-256",sha(encoded(plan)))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    main()
