"""Independent expression of each frozen policy for per-query cross checks."""
from functools import lru_cache

from recheck import RD,read,require
from design import doc,project
from verify_learning import matrix,predict


@lru_cache(maxsize=1)
def weights():
    return read(RD/"agents/A4/submission/weights.bin")["weights"]


def separation(values):
    v=sorted(values)
    return (v[-1]-v[-2])/(v[-1]-v[0]) if len(v)>1 and v[0]!=v[-1] else 0.


def inspect(row,ref,slots,ids,native):
    raw=row["x"]["raw"]
    loc=row["local"]
    x=row["x"]
    allowed=[c for c in raw if c in slots]
    documents={d:[c for c in allowed if doc(c)==d] for d in set(map(doc,slots))}
    values={a:{} for a in ("A1","A3","A5")}
    seed=set(x["seeds"])
    band={}
    adjusted={}
    for c in allowed:
        d,i=ids[c]
        band[c]=[j for j in raw if ids[j][0]==d and abs(ids[j][1]-i)==1 and (c in seed or j in seed)]
        neighbor_delta=sum(loc[j]-raw[j] for j in band[c] if j in allowed)
        adjusted[c]=(2*raw[c]+loc[c])-neighbor_delta/(1+len(band[c]))
    toks=x["text"].casefold().split()
    lead_words=" ".join(toks[:2]) in ("what is","who is","who was","where is")
    question_bonus=(.06 if len(toks)<=7 else .03 if lead_words and len(toks)<=11 else 0.)
    if not toks or any(ch.isdigit() for ch in x["text"]):
        question_bonus=0.
    order2=[]
    for d,candidates in documents.items():
        stack=[j for j in reversed(slots) if doc(j)==d]
        while stack:
            u=stack.pop()
            if stack:
                v=stack[-1]
                if v in band[u] and loc[v]>raw[v] and (adjusted[v],-ids[v][1])>(adjusted[u],-ids[u][1]):
                    order2.append(stack.pop())
            order2.append(u)
        first_seed=next(s for s in x["seeds"] if doc(s)==d)
        boost=3*max(0.,max(raw[i] for i in seed if doc(i)==d)-raw[x["seeds"][-1]])
        boost+=.06 if ids[first_seed][1]==0 else 0.
        sep_d=separation([raw[c] for c in candidates])
        sep_l=separation([loc[c] for c in candidates])
        w=.5*(1.+sep_l)/(1.+sep_d)
        for c in candidates:
            values["A1"][c]=raw[c]+w*loc[c]
            first=c in seed and ids[c][1]==0
            value=2*raw[c]+loc[c]
            if len(candidates)>1 and c in seed:
                if first:
                    runner=max((z for z in candidates if z!=c),key=lambda z:2*raw[z]+loc[z])
                    if ids[runner][1]==1:
                        value+=.02
                if (d,ids[c][1]+1) not in native:
                    value-=.06
            values["A3"][c]=value
            values["A5"][c]=(2*raw[c]+loc[c]+boost)+(question_bonus if first else 0.)
    require(project(slots,order2)[:10]==ref["A2"][0],"A2 adjacency")
    for key,z in values.items():
        order=sorted(allowed,key=z.get,reverse=True)
        require(project(slots,order)[:10]==ref[key][0],"Different formula "+key)
    observed=predict(matrix(row,slots,ids,native),slots,weights())
    require(observed==ref["A4"][0],"Different model calculation")
    require(ref["A6"]==ref["combo"],"Different fixed switch")
