"""Exploratory post hoc decomposition using only the recorded candidate scores."""
import json
import numpy as np
from analyze import archive, OUT, CAL, N, merge, measure, paired, save

def main():
    _,_,questions=archive()
    by_id={}
    for b in sorted((OUT/"neighbors").glob("block-*.json")):
        by_id.update(json.loads(b.read_bytes()))
    assert len(by_id)==N
    vals=[]
    for q in questions[CAL:CAL+N]:
        row=by_id[q["query_id"]]
        a=row["seeds"]
        candidate_order={k:i for i,k in enumerate(row["candidates"])}
        def order(k):
            return -row["contextual"][k],candidate_order[k]
        fixed=sorted(a,key=order)
        expanded=sorted(row["candidates"],key=order)[:10]
        assert expanded==row["methods"]["local"]
        vals.append([measure(q,l) for l in (a,merge(a,fixed),merge(a,expanded))])
    mat=np.array(vals)
    base,restricted,hop=mat.transpose(1,0,2)
    assert np.array_equal(base[:,1],restricted[:,1])
    deltas=hop-base
    labels=["from_miss_to_hit","from_hit_to_miss","both_hit","both_miss"]
    masks=[deltas[:,1]>0,deltas[:,1]<0,(base[:,1]==1)&(hop[:,1]==1),(base[:,1]==0)&(hop[:,1]==0)]
    assert np.sum(masks,axis=0).min()==np.sum(masks,axis=0).max()==1
    out=OUT/"evaluation"
    rows=[]
    for name,mask in zip(labels,masks,strict=True):
        rows.append(dict(subset=name,n=int(mask.sum()),improved=int((deltas[mask,0]>0).sum()),
                         worsened=int((deltas[mask,0]<0).sum()),contribution=deltas[mask,0].sum()/N))
    save(out,"attribution.csv",rows)
    info=[]
    for name,x,y in [("fixed_ten_minus_independent",restricted,base),("expanded_minus_fixed_ten",hop,restricted)]:
        delta=x-y
        ci=paired(delta[:,:1])[0]
        info.append(dict(comparison=name,ndcg10=x[:,0].mean(),recall10=x[:,1].mean(),hit1=x[:,2].mean(),
                         delta=delta[:,0].mean(),lo=ci[0],hi=ci[1]))
    save(out,"expansion.csv",info)
    print(rows,info)

if __name__=="__main__":
    main()
