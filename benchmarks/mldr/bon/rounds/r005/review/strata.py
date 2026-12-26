"""Measure sensitivity to the share of gold chunks which are document openings."""
import gzip
import json
import sys

import numpy as np

from recheck import bon,RD,HERE,CODES,require,emit
from compare import unpack,score
from bootstrap import intervals


def crossover(opening,body):
    """Share at which the two fixed observed stratum effects would cancel."""
    if opening*body>=0:
        return ""
    return -body/(opening-body)


def examine(stage):
    bon.main_only()
    bon.check_rules(RD)
    require(stage in ("explore","validation"),"Development only")
    with gzip.open(HERE/"raw"/stage/"audit.jsonl.gz","rt",encoding="utf8") as f:
        rows=[json.loads(line) for line in f]
    methods=unpack(rows)
    names=list(CODES)
    labels=np.array([r["first_gold"] for r in rows])
    sources=np.array([r["source"] for r in rows])
    if stage=="explore":
        from panel import load_part
        from recheck import PREV
        all_rows=load_part(stage)
        for tag,root,code in [("A1_OOF",RD,"A1"),("T_OOF",PREV,"A4")]:
            ranks=[]
            with gzip.open(bon.seat(root,code)/"artifacts/rankings.jsonl.gz","rt",encoding="utf8") as f:
                for row,q,line in zip(rows,all_rows,f,strict=True):
                    pred=json.loads(line)
                    require(q["qid"]==row["qid"]==pred["qid"],"Wrong OOF alignment")
                    top=pred["ranks"]["OOF"]
                    ranks.append(top.index(q["gold"])+1 if q["gold"] in top else 0)
            ranks=np.array(ranks)
            methods[tag]=dict(ndcg10=score(ranks),hit1=(ranks==1)*1.)
        names[0]="A1_OOF"
    old_model="T_OOF" if stage=="explore" else "T"
    pairs=[(k,"G" if k=="A6" else "H") for k in names]+[("H","K100"),("P","H"),(old_model,"H"),("Q","H"),("A6","P")]
    pairs.extend((a,b) for a in names[:-1] for b in (old_model,"P","Q"))
    result=[]
    sensitivity=[]
    for mask,name in ((labels,"opening"),(~labels,"body")):
        vecs=[]
        for a,b in pairs:
            y,z=methods[a],methods[b]
            d=(y["ndcg10"]-z["ndcg10"])[mask]
            head=(y["hit1"]-z["hit1"])[mask]
            vecs.append(d)
            result.append(dict(method=a,reference=b,group=name,n=len(d),fraction=mask.mean(),
                delta=d.mean(),to_first=int((head>0).sum()),from_first=int((head<0).sum())))
        for rec,(lo,hi) in zip(result[-len(pairs):],intervals(vecs,list(sources[mask])),strict=True):
            rec.update(ci_low=lo,ci_high=hi)
    for i,(a,b) in enumerate(pairs):
        x,y=result[i]["delta"],result[i+len(pairs)]["delta"]
        mean=labels.mean()*x+(1-labels.mean())*y
        require(abs(mean-(methods[a]["ndcg10"]-methods[b]["ndcg10"]).mean())<1.e-12,"Bad mixture")
        sensitivity.append(dict(method=a,reference=b,observed=mean,break_even=crossover(x,y),
            share25=.25*x+.75*y,share50=.5*(x+y),share75=.75*x+.25*y))
    emit(HERE/(stage+"-strata.csv"),result)
    emit(HERE/(stage+"-sensitivity.csv"),sensitivity)
    print(stage,"opening/body",labels.sum(),(~labels).sum())


if __name__=="__main__":
    examine(sys.argv[1])
