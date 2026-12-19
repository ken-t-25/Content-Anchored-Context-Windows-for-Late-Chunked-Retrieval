"""Independent reconstruction using native indices, not the candidate implementations."""
from functools import lru_cache
import struct

from recheck import RD,require
from design import doc,ranked,BASE,gaps
from verify_learning import matrix


@lru_cache(maxsize=1)
def coefficients():
    return struct.unpack("<8d",(RD/"agents/A4/submission/weights.bin").read_bytes())


def confirm(x, local, catalogue, refs):
    raw,seeds=x["raw"],x["seeds"]
    k=refs[BASE][1]
    paid={c:local[c] for c in raw if c in k}
    g=gaps(x)
    second=(sorted(g.values(),reverse=True)+[max(g.values())])[1]
    a1={s:3*max(0.,v-second) for s,v in g.items()}
    cross=doc(max(paid,key=raw.get))!=doc(max(paid,key=paid.get))
    a2={s:(1.5 if cross else 3)*v for s,v in g.items()}
    a3,a5={},{}
    for d,v in g.items():
        offsets=[catalogue[c][1] for c in seeds if doc(c)==d]
        runs=sum(i-1 not in offsets for i in offsets)
        a3[d]=1.5*v+.75*max(g.values())*(1-1/runs)
        a5[d]=3*v+(.06 if offsets[0]==0 else 0.)
    for a,b in (("A1",a1),("A2",a2),("A3",a3),("A5",a5)):
        require(refs[a][0]==ranked(x,k,paid,b),"Independent reconstruction failed for "+a)
    z=dict(zip(k,matrix(x,paid,k)@coefficients(),strict=True))
    expected=sorted(paid,key=z.get,reverse=True)[:10]
    require(all(abs(z[c]-z[j])<1e-11 for c,j in zip(expected,refs["A4"][0],strict=True)),
            "A4 and independent logits disagree")
    require(refs["A6"]==refs["combo"],"Gate formula mismatch")
