"""Recreate the A4 fit and check its split, likelihood gradient and OOF predictions."""
import gzip
import json
import math
import struct
import subprocess
import sys

import numpy as np

from recheck import RD,HERE,bon,read,digest,require,emit,read_lines,check,pretty,write_once
from panel import encode,load_part
from design import doc,measure,fixed_pool,gaps
from bootstrap import intervals

A4=RD/"agents/A4"
REFIT=HERE/"raw/refit"
PREFIX="csc2508/bon/r003/A4/fold/0/"


def matrix(x, local, k):
    by_doc={}
    for c in k:
        by_doc.setdefault(doc(c),[]).append(c)
    raw,seeds=x["raw"],x["seeds"]
    t=raw[seeds[-1]]
    f={c:2*raw[c]+local[c] for c in k}
    peaks={d:max(raw[c] for c in group if c in seeds) for d,group in by_doc.items()}
    result={}
    for d,group in by_doc.items():
        hi=max(f[c] for c in group)
        best=max(local[c] for c in group)
        other=max((v for j,v in peaks.items() if j!=d),default=peaks[d])
        shared=[(hi-3*t)/.09,max(peaks[d]-t,0.)/.03,(best-t)/.03,
                math.log(len(set(group)&set(seeds))),
                math.log(sum(math.exp((f[c]-hi)/.09) for c in group)),
                math.log(sum(math.exp((local[c]-best)/.03) for c in group)),
                max(0.,peaks[d]-other)/.03]
        for c in group:
            result[c]=[(f[c]-hi)/.09,*shared]
    return np.asarray([result[c] for c in k])


def run():
    bon.main_only()
    bon.check_rules(RD)
    if not (REFIT/"submission/weights.bin").is_file():
        subprocess.run([sys.executable,"-B",str(A4/"submission/fit.py"),str(REFIT)],
                       stdout=subprocess.PIPE,check=True)
    for f in REFIT.rglob("*"):
        if f.is_file():
            path = A4/f.relative_to(REFIT)
            if f.name.endswith(".gz"):
                require(gzip.decompress(f.read_bytes())==gzip.decompress(path.read_bytes()),"Different predictions")
            else:
                require(path.read_bytes()==f.read_bytes(),"A4 refit mismatch "+str(f.name))
    panel=load_part("explore")
    oof=REFIT/"artifacts/oof"
    meta=read(oof/"folds.json")
    require(meta["prefix"]==PREFIX and len(meta["folds"])==5,"Unknown fold convention")
    sources=[r["source"] for r in panel]
    unique=sorted(set(sources),key=lambda s:digest((PREFIX+s).encode()))
    require(len(sources)==len(unique)==4396,"Unexpected source duplicates")
    assign={s:i%5 for i,s in enumerate(unique)}
    full_weights=struct.unpack("<8d",(REFIT/"submission/weights.bin").read_bytes())
    w=np.array([fold["weights"] for fold in meta["folds"]]+[full_weights])
    require(np.all(w[:,0]>0) and w.shape==(6,8),"Invalid fitted shape")
    deriv=10.*(w-np.array([1.,1.,1.,0.,0.,0.,0.,0.]))
    fitting=[[] for _ in range(6)]
    metrics={k:[] for k in ("oof","full","half","zero","fit")}
    outputs={}
    for name in metrics:
        folder=(REFIT/"artifacts"/name) if name!="fit" else (A4/"artifacts/main-check")
        outputs[name]=read_lines(folder,read(folder/"metrics.json"))
    for i,row in enumerate(panel):
        x,source=row["x"],row["source"]
        j=assign[source]
        k=fixed_pool(x,gaps(x))
        features=matrix(x,row["local"],k)
        logits=w@features.T
        if row["gold"] in k:
            z=np.exp(logits-logits.max(axis=1,keepdims=True))
            diff=(z/z.sum(axis=1,keepdims=True))@features-features[k.index(row["gold"])]
            diff[j]=0
            deriv+=diff
            for fold in range(6):
                if fold!=j:
                    fitting[fold].append(source)
        for name,rs in outputs.items():
            q=rs[i]
            require((q["qid"],q["source"],q["requested"])==(row["qid"],source,k),"OOF alignment")
            if name!="fit":
                require(q["fold"]==j,"Fold leakage")
            m=measure(row,q["ranking"],k)
            check(m,q["candidate"])
            metrics[name].append(m["ndcg10"])
            if name in ("fit","oof"):
                values=dict(zip(k,logits[j if name=="oof" else 5],strict=True))
                order=sorted((c for c in x["raw"] if c in values),key=values.get,reverse=True)
                require(set(q["ranking"])<=set(k) and
                        all(abs(values[a]-values[b])<1e-11 for a,b in zip(order[:10],q["ranking"],strict=True)),
                        "Conditional ranking not reproduced")
    by={key:np.asarray(v) for key,v in metrics.items()}
    fold_rows=[]
    for j in range(6):
        hold=np.asarray([j==5 or assign[s]==j for s in sources])
        if j<5:
            spec=meta["folds"][j]
            require(spec["fit_sources_sha256"]==digest(encode(sorted(fitting[j])))
                    and spec["n_held"]==hold.sum() and spec["n_fit"]==len(fitting[j]),"Split mismatch")
        fold_rows.append(dict(fold=j if j<5 else "all",n_train=len(fitting[j]),n_eval=int(hold.sum()),
                         grad_max=float(np.abs(deriv[j]).max()),**{k:v[hold].mean() for k,v in by.items()},
                         oof_minus_full=(by["oof"]-by["full"])[hold].mean()))
    require(abs(deriv).max()<.001,"Penalized likelihood gradient too large")
    emit(HERE/"learning-folds.csv",fold_rows)
    deltas=[by["oof"]-by[k] for k in ("full","half","zero")]
    tests=[]
    for b,d,(low,high) in zip(("full","half","zero"),deltas,intervals(deltas,sources),strict=True):
        tests.append(dict(reference=b,delta=d.mean(),ci_low=low,ci_high=high,
                          better=int((d>0).sum()),worse=int((d<0).sum())))
    emit(HERE/"learning-oof.csv",tests)
    print(len(panel),"matched, max gradient",abs(deriv).max(),tests[0])


if __name__=="__main__":
    run()
