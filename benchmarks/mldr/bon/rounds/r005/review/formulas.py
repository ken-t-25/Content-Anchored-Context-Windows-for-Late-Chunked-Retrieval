"""Re-express each frozen within-source rule independently of the submissions."""
from functools import lru_cache
import re

from recheck import RD,read,require
from design import doc,project
from verify_learning import matrix,predict


@lru_cache(maxsize=1)
def weights():
    return read(RD/"agents/A1/submission/weights.bin")["weights"]


def inspect(row,ref,slots,ids,native):
    x=row["x"]
    text=x["text"]
    raw=x["raw"]
    allowed=[c for c in raw if c in slots]
    loc={c:row["local"][c] for c in allowed}
    by_doc={d:[c for c in allowed if doc(c)==d] for d in set(map(doc,slots))}
    F={c:2*raw[c]+loc[c] for c in allowed}
    seed=set(x["seeds"])
    def check(a,order):
        require(project(slots,order)[:10]==ref[a][0],"Disagreement with independent formula "+a)
    require(predict(matrix(row,slots),slots,weights())==ref["A1"][0],"A1 coefficients")
    require(ref["A6"]==ref["combo"],"A6 expected gated P")
    # A2 only uses edges where both endpoints are paid and at least one is a seed.
    def neighbors(c):
        return [j for j in by_doc[doc(c)] if (c in seed or j in seed)
                and abs(ids[j][1]-ids[c][1])==1]
    values={}
    for c in allowed:
        excess=[loc[j]-loc[c]-max(0.,raw[j]-raw[c]) for j in neighbors(c)]
        values[c]=F[c]-.5*max([0.]+excess)
    check("A2",sorted(allowed,key=values.get,reverse=True))

    challenge=[]
    short=len(text.split())<12 and not any(ch.isdigit() for ch in text)
    for group in by_doc.values():
        order=sorted(group,key=F.get,reverse=True)
        if short and len(order)>1:
            a,b=order[:2]
            ahead=all(raw[a]>raw[c] and loc[a]>loc[c] for c in order[1:])
            if ahead and 0<F[a]-F[b]<.024 and loc[a]-loc[b]<raw[a]-raw[b]:
                order[:2]=[b,a]
        challenge.extend(order)
    check("A5",challenge)

    # A second implementation of P, using verified catalogue boundaries.
    ends={c for c in seed if (doc(c),ids[c][1]+1) not in native}
    prior={c:F[c]-.06*(c in ends) for c in allowed}
    for group in by_doc.values():
        ordered=sorted(group,key=F.get,reverse=True)
        rival=next((c for c in ordered if ids[c][1]!=0),None)
        if rival and ids[rival][1]==1:
            for c in group:
                if c in seed and ids[c][1]==0:
                    prior[c]+=.02
    sequence=project(slots,sorted(allowed,key=prior.get,reverse=True))
    require(sequence[:10]==ref["P"][0],"Reference P changed")
    # A3 only restores the H winner of the document holding the first slot.
    incumbent,challenger=slots[0],sequence[0]
    veto=incumbent in ends and 2*(raw[incumbent]-raw[challenger])>.03 and loc[incumbent]<loc[challenger]
    check("A3",[incumbent]+[c for c in sequence if c!=incumbent] if veto else sequence)
    # A4's query filter controls both of P's adjustments.
    words=re.findall(r"\w+",text.casefold())
    specific=set("after before during between according many much often number year "
                 "percentage difference compared role".split())
    broad=bool(words and words[0] in ("what","who","where") and specific.isdisjoint(words) and
               not any(ch.isdigit() for ch in text) and
               (len(words)<=10 or (len(words)<=14 and words[1] in ("is","are"))))
    check("A4",sequence if broad else slots)
    return dict(veto=veto,broad=broad,challenged=ref["A5"][0][0]!=incumbent)
