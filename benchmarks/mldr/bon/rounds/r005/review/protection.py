"""Head protection relative to H, using prior methods as paired counterfactuals."""
import gzip
import json
import sys

import numpy as np

from recheck import RD,PREV,HERE,CODES,bon,require,emit
from panel import load_part
from headroom import feasible
from design import doc,controls


def table(base,old,new):
    up=old&~base
    down=~old&base
    out=dict(prior_up=int(sum(up)),prior_down=int(sum(down)),kept=int(sum(up&new)),
             missed=int(sum(up&~new)),protected=int(sum(down&new)),still_lost=int(sum(down&~new)),
             new_up=int(sum(~base&~old&new)),new_down=int(sum(base&old&~new)))
    require(out["kept"]+out["new_up"]-out["still_lost"]-out["new_down"]==int(new.sum()-base.sum()),
            "Wrong protection accounting")
    return out


def analyze(stage):
    bon.main_only()
    bon.check_rules(RD)
    require(stage in ("explore","validation"),"Development only")
    rows=load_part(stage)
    with gzip.open(HERE/"raw"/stage/"audit.jsonl.gz","rt",encoding="utf8") as f:
        info=[json.loads(line) for line in f]
    hit={a:np.array([r["out"][a][0]==1 for r in info]) for a in ("H","P","T","Q",*CODES[:5])}
    if stage=="explore":
        for a,rd,seat in (("A1",RD,"A1"),("T",PREV,"A4")):
            with gzip.open(bon.seat(rd,seat)/"artifacts/rankings.jsonl.gz","rt",encoding="utf8") as f:
                for i,(row,line) in enumerate(zip(rows,f,strict=True)):
                    r=json.loads(line)
                    require(r["qid"]==row["qid"],"Wrong OOF records")
                    hit[a][i]=r["ranks"]["OOF"][0]==row["gold"]
            hit[a+"_OOF"]=hit.pop(a)
    hard=[]
    for row,r in zip(rows,info,strict=True):
        require(row["qid"]==r["qid"],"Wrong identities")
        impossible=False
        if r["why"]=="can_promote":
            x=row["x"]
            _,slots=controls(x,row["local"])
            pool=[c for c in x["raw"] if c in slots and doc(c)==row["source"]]
            impossible=feasible(pool,row["gold"],x["raw"],row["local"]) in ("one_rival","incompatible")
        hard.append(impossible)
    hard=np.array(hard)
    opening=np.array([r["first_gold"] for r in info])
    tail=np.array([r["end_seed"] for r in info])
    scopes={"all":np.ones(len(rows),bool),"opening":opening,"body":~opening,"end_seed":tail,
            "body_except_end_seed":~(tail|opening),"impossible":hard,
            "impossible_opening":hard&opening,"impossible_body":hard&~opening}
    current=[a for a in hit if a.startswith("A")]
    previous=[a for a in hit if a[0] in "PQT"]
    effects=[]
    reach=[]
    hist=np.logical_or.reduce([hit[a] for a in previous])
    curr=np.logical_or.reduce([hit[a] for a in current])
    for group,m in scopes.items():
        for new in current:
            for ref in previous:
                effects.append(dict(method=new,reference=ref,group=group,n=int(m.sum()),
                                    **table(hit["H"][m],hit[ref][m],hit[new][m])))
        for name,h in [(a,hit[a]) for a in current+previous]+[("any_current",curr),("any_prior",hist)]:
            add=h&~hit["H"]&m
            reach.append(dict(method=name,group=group,n=int(m.sum()),up=int(add.sum()),
                              down=int((~h&hit["H"]&m).sum()),also_prior=int((add&hist).sum()),
                              only_new=int((add&~hist).sum()),also_current=int((add&curr).sum())))
    emit(HERE/(stage+"-protection.csv"),effects)
    emit(HERE/(stage+"-reach.csv"),reach)
    print(stage,"impossible",sum(hard),"rescued by at least one candidate",sum(hard&curr),
          "outside prior union",sum(hard&curr&~hist))


if __name__=="__main__":
    analyze(sys.argv[1])
