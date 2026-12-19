"""Post-ranking diagnostics. Labels define strata and ideal upper bounds only."""
from collections import Counter,defaultdict
from fractions import Fraction
import gzip
import json
import sys

from recheck import RD,HERE,bon,require,emit,CODES,read
from design import controls,doc,diagnostics
from panel import load_part
from mechanisms import identities


def feasible(candidates, gold, raw, local):
    """Find whether one nonnegative D/L blend ever puts gold first within a source.

    Each rival supplies an interval for the D weight, with strict comparison if
    that rival would win a tie by corpus order. Exact on stored binary floats.
    """
    low,high=Fraction(0),Fraction(1)
    exclude_lo=exclude_hi=False
    before=True
    for c in candidates:
        if c==gold:
            before=False
            continue
        d=Fraction(raw[gold])-Fraction(raw[c])
        l=Fraction(local[gold])-Fraction(local[c])
        if max(d,l)<0 or (max(d,l)==0 and before):
            return "one_rival"
        if d==l:
            continue
        cut=-l/(d-l)
        if d>l:
            if cut>low:
                low,exclude_lo=cut,before
            elif cut==low:
                exclude_lo |= before
        else:
            if cut<high:
                high,exclude_hi=cut,before
            elif cut==high:
                exclude_hi |= before
    if low>high or (low==high and (exclude_lo or exclude_hi)):
        return "incompatible"
    if low==0 and not exclude_lo:
        return "pure_L"
    if high==1 and not exclude_hi:
        return "pure_D"
    return "interior"


def examine(stage,pre=False):
    bon.main_only()
    bon.check_rules(RD)
    require(stage in ("explore","validation") and (not pre or stage=="explore"),"Invalid group")
    if stage=="validation":
        require(tuple(read(HERE/"validation.json"))==CODES,"Official review incomplete")
    rows=load_part(stage)
    catalog=identities()
    if pre:
        audit=[None]*len(rows)
    else:
        with gzip.open(HERE/"raw"/stage/"audit.jsonl.gz","rt",encoding="utf8") as f:
            audit=[json.loads(line) for line in f]
    groups=Counter()
    movement=defaultdict(Counter)
    for row,info in zip(rows,audit,strict=True):
        x,loc,gold=row["x"],row["local"],row["gold"]
        refs,slots=controls(x,loc)
        q=diagnostics(row,catalog,refs,slots)
        key=q["why"]
        if key=="can_promote":
            pool=[c for c in x["raw"] if c in slots and doc(c)==row["source"]]
            key=feasible(pool,gold,x["raw"],loc)
            for base in ("pure_D","pure_L"):
                require((key==base)==(gold==refs[base[-1]][0][0]),"Endpoint classification")
        groups[key]+=1
        if info:
            require(all(info[k]==v for k,v in q.items() if k!="out"),"Audit labels changed")
            for a in CODES[:-1]:
                got=info["out"][a][0]
                old=info["out"]["H"][0]
                move=movement[a,key]
                move["gain"]+=int(got==1 and old!=1)
                move["loss"]+=int(got!=1 and old==1)
                move["in10"]+=int(bool(got) and not old)
                move["out10"]+=int(not got and bool(old))
    out=[dict(group=k,n=v,frac=v/len(rows)) for k,v in sorted(groups.items())]
    if pre:
        emit(HERE/"preflight-headroom.csv",out)
    else:
        emit(HERE/(stage+"-headroom.csv"),out)
        emit(HERE/(stage+"-rescues.csv"),[dict(method=a,group=k,n=groups[k],**counts)
                                          for (a,k),counts in sorted(movement.items())])
        if stage=="explore":
            require((HERE/"preflight-headroom.csv").read_bytes()==(HERE/"explore-headroom.csv").read_bytes(),"Strata changed")
    print(stage,groups)


if __name__=="__main__":
    tag,=sys.argv[1:]
    examine("explore" if tag=="preflight" else tag,tag=="preflight")
