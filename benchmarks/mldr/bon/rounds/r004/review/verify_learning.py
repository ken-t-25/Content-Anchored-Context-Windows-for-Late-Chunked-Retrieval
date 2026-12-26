"""A4 independent reconstruction, including group membership and model optimum."""
from hashlib import sha256
from math import log,fsum
import gzip
import json

import numpy as np

from recheck import RD,HERE,bon,read,emit,require,pretty
from panel import load_part
from mechanisms import identities
from design import doc,project,controls
from bootstrap import intervals


def matrix(row,slots,ids,native):
    x=row["x"]
    raw=x["raw"]
    seeds=set(x["seeds"])
    vec={}
    for c in raw:
        if c not in slots:
            continue
        d,i=ids[c]
        peers=[j for j in raw if (c in seeds or j in seeds) and
               ids[j][0]==d and abs(ids[j][1]-i)==1]
        excess=max([raw[c]]+[raw[j] for j in peers])-raw[c]
        vec[c]=[raw[c],row["local"][c],excess,log(x["tokens"][c]),int(c in seeds),
                int(c in seeds and i==0),int(c in seeds and (d,i+1) not in native)]
    return vec


def predict(mat,slots,weights):
    score={c:fsum(a*b for a,b in zip(features,weights,strict=True)) for c,features in mat.items()}
    return project(slots,sorted(mat,key=score.get,reverse=True))[:10]


def refit(groups,model):
    """Rebuild using rectangular masked arrays and the Hessian of the grouped log loss."""
    n,m=len(groups),max(len(g[0]) for g in groups)
    z=np.zeros((n,m,7))
    mask=np.zeros((n,m),bool)
    target=np.zeros((n,m))
    for i,(vec,j) in enumerate(groups):
        z[i,:len(vec)]=vec-vec.mean(0)
        mask[i,:len(vec)]=True
        target[i,j]=1.
    rms=np.sqrt((z*z).sum((0,1))/mask.sum())
    rms[rms==0]=1.
    require(n==model["groups"] and mask.sum()==model["segments"],"Wrong training size")
    np.testing.assert_allclose(rms,model["rms"],rtol=1e-11,atol=1e-13)
    z/=rms
    def evaluate(w):
        scores=z@w
        scores[~mask]=-np.inf
        scores-=scores.max(axis=1)[:,None]
        prob=np.exp(scores)
        prob/=prob.sum(1)[:,None]
        loss=-np.log(prob[target>0]).mean()+.005*(w@w)
        gradient=np.einsum("ij,ijk->k",prob-target,z)/n+.01*w
        centered=z-np.einsum("ij,ijk->ik",prob,z)[:,None,:]
        hess=np.einsum("ij,ijk,ijl->kl",prob,centered,centered)/n+.01*np.eye(7)
        return loss,gradient,hess
    w=np.zeros(7)
    for _ in range(40):
        value,grad,hessian=evaluate(w)
        if np.abs(grad).max()<1e-10:
            break
        step=np.linalg.solve(hessian,grad)
        step_size=1.
        while evaluate(w-step_size*step)[0]>value+1.e-13:
            step_size*=.5
            require(step_size>1.e-10,"Refit line search")
        w-=step_size*step
    else:
        raise ValueError("Refit did not converge")
    actual=rms*np.asarray(model["weights"])
    np.testing.assert_allclose(model["standardized"],actual,atol=1e-12,rtol=0.)
    loss,g,_=evaluate(actual)
    err=float(np.abs(actual-w).max())
    require(err<1.1e-6 and abs(loss-model["loss"])<1.e-11 and np.abs(g).max()<=1.01e-8,"Fit mismatch")
    return err,float(np.abs(g).max())


def verify():
    bon.main_only()
    bon.check_rules(RD)
    seat=bon.seat(RD,"A4")
    cfg=read(seat/"submission/config.json")
    require((cfg["folds"],cfg["fold_prefix"],cfg["ridge"])==(5,"r004/A4/0/",.01),"Changed specification")
    rows=load_part("explore")
    ids=identities()
    native=set(ids.values())
    names=[[r["qid"],r["source"]] for r in rows]
    sorted_sources=sorted({s for _,s in names},key=lambda s:sha256(("r004/A4/0/"+s).encode()).hexdigest())
    require(len(sorted_sources)==len(rows)==4396,"Unexpected source grouping")
    fold={s:i%5 for i,s in enumerate(sorted_sources)}
    eligible={}
    evidence=[]
    for i,r in enumerate(rows):
        ref,slots=controls(r["x"],r["local"])
        mat=matrix(r,slots,ids,native)
        choices=[c for c in mat if doc(c)==r["source"]]
        if len(choices)>1 and r["gold"] in choices:
            eligible[i]=(np.array([mat[c] for c in choices]),choices.index(r["gold"]))
        evidence.append((mat,slots))
    models={}
    records=[]
    for f in [0,1,2,3,4,None]:
        file="full" if f is None else "fold-"+str(f)
        fit=json.loads(gzip.decompress((seat/"artifacts/fit"/(file+".json.gz")).read_bytes()))
        group=[i for i in eligible if fold[names[i][1]]!=f]
        require(fit["train"]==[pair for pair in names if fold[pair[1]]!=f] and
                fit["held"]==[pair for pair in names if fold[pair[1]]==f] and
                fit["fitted"]==[names[i] for i in group],"Incorrect partition")
        model=fit["model"]
        if f is None:
            require(pretty(model)==(seat/"submission/weights.bin").read_bytes(),"Wrong weight file")
        err,g=refit([eligible[i] for i in group],model)
        models[f]=model["weights"]
        records.append(dict(fold=file,train=len(fit["train"]),fitted=len(group),held=len(fit["held"]),
                             max_standardized_error=err,max_gradient=g))
    diff=[]
    with gzip.open(seat/"artifacts/rankings.jsonl.gz","rt",encoding="utf8") as file:
        for r,(mat,slots),line in zip(rows,evidence,file,strict=True):
            saved=json.loads(line)
            require(saved["qid"]==r["qid"],"Wrong identity")
            ranks=saved["ranks"]
            for key,f in (("OOF",fold[r["source"]]),("final",None)):
                require(predict(mat,slots,models[f])==ranks[key],"Independent scoring mismatch")
            def dcg(top):
                return log(2)/log(2+top.index(r["gold"])) if r["gold"] in top else 0.
            diff.append(dcg(ranks["OOF"])-dcg(slots[:10]))
    delta=np.array(diff)
    for f,r in enumerate(records):
        subset=delta[[fold[s]==f for _,s in names]] if f<5 else delta
        r["oof_delta_H"]=subset.mean()
        r["oof_up"]=int((subset>0).sum())
        r["oof_down"]=int((subset<0).sum())
    lo,hi=intervals([diff],[s for _,s in names])[0]
    emit(HERE/"fit-audit.csv",records)
    emit(HERE/"oof.csv",[dict(n=len(delta),delta=delta.mean(),ci_low=lo,ci_high=hi)])
    print("A4 six fits and OOF verified",records[-1],lo,hi)


if __name__=="__main__":
    verify()
