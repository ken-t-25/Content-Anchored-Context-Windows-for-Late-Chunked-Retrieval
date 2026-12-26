"""Explain actual A4 head changes with the seven signed feature contributions, without rescoring alternatives."""
from collections import defaultdict
import json
import gzip
import math
import sys
import numpy as np

from recheck import RD,HERE,bon,read,require,emit
from verify_learning import matrix,identities,load_part,controls,predict


def explain(stage):
    bon.main_only()
    bon.check_rules(RD)
    require(stage in ("explore","validation"),"Development only")
    rows=load_part(stage)
    sub=bon.seat(RD,"A4")
    model=read(sub/"submission/weights.bin")
    if stage=="explore":
        folds=[json.loads(gzip.decompress((sub/"artifacts/fit"/f"fold-{i}.json.gz").read_bytes())) for i in range(5)]
        params={s:f["model"]["weights"] for f in folds for _,s in f["held"]}
        records=sub/"artifacts/rankings.jsonl.gz"
    else:
        require("A4" in read(HERE/"validation.json"),"Incomplete evaluation")
        params={r["source"]:model["weights"] for r in rows}
        records=HERE/"raw/validation/A4/per_query.jsonl.gz"
    ids=identities()
    native=set(ids.values())
    groups=defaultdict(list)
    with gzip.open(records,"rt",encoding="utf8") as f:
        for line,row in zip(f,rows,strict=True):
            pred=json.loads(line)
            require(pred["qid"]==row["qid"],"Mismatched prediction")
            rank=pred["ranks"]["OOF"] if stage=="explore" else pred["ranking"]
            x=row["x"]
            _,slots=controls(x,row["local"])
            weights=params[row["source"]]
            features=matrix(row,slots,ids,native)
            require(predict(features,slots,weights)==rank,"Different learned ordering")
            old,new=slots[0],rank[0]
            if old==new:
                continue
            require(ids[old][0]==ids[new][0],"First document changed")
            delta=np.array(weights)*(np.asarray(features[new])-np.asarray(features[old]))
            require(math.fsum(delta)>-1e-11,"Selected lower logit")
            event="rescue" if row["gold"]==new else ("loss" if row["gold"]==old else "both_wrong")
            groups[event].append(delta)
    out=[]
    for event,moves in sorted(groups.items()):
        a=np.asarray(moves)
        for j,feature in enumerate(model["features"]):
            out.append(dict(event=event,n=len(moves),feature=feature,positive=int((a[:,j]>0).sum()),
                negative=int((a[:,j]<0).sum()),mean_term=float(a[:,j].mean()),
                largest_positive=int(((a.argmax(1)==j)&(a[:,j]>0)).sum())))
    emit(HERE/(stage+"-terms.csv"),out)
    print(stage,{k:len(v) for k,v in groups.items()})


if __name__=="__main__":
    explain(sys.argv[1])
