"""Audit every recorded exploration ranking including the losing hypotheses."""
import sys
import json
import gzip
import math
from recheck import RD,HERE,bon,read,read_lines,emit,require,check
from design import controls,BASE,measure,doc
from panel import load_part


def inspect(codes):
    bon.main_only()
    bon.check_rules(RD)
    rows=load_part("explore")
    refs=[controls(r["x"],r["local"])[0] for r in rows]
    for a in codes:
        seat=bon.seat(RD,a)
        ledger=read(seat/"artifacts/ledger.json")
        kinds={e["name"]:e["kind"] for e in ledger}
        require(len(kinds)==len(ledger) and kinds["final"]=="primary","Missing or duplicate setting")
        standard={"H","D","L"} if a!="A6" else {"H","P","closed","G"}
        require(standard=={n for n,k in kinds.items() if k=="control"},"Incomplete controls")
        require({n for n,k in kinds.items() if k=="oof"}==({"OOF"} if a=="A1" else set()),"Check OOF")
        require(all(e["evidence"]=="artifacts/rankings.jsonl.gz" for e in ledger),"Wrong evidence")
        folder=seat/"artifacts/main-check"
        details=read_lines(folder,read(folder/"metrics.json"))
        totals={n:dict.fromkeys(("ndcg10","recall10","hit1","tokens"),0.) for n in kinds}
        with gzip.open(seat/"artifacts/rankings.jsonl.gz","rt",encoding="utf-8-sig") as stream:
            for row,ref,q,line in zip(rows,refs,details,stream,strict=True):
                r=json.loads(line)
                require(r["qid"]==row["qid"]==q["qid"] and q["source"]==row["source"],"Wrong query")
                require(set(r["ranks"])==set(kinds) and r["ranks"]["final"]==q["ranking"],"Missing setting or trial mismatch")
                for name,top in r["ranks"].items():
                    if name in standard or a=="A6" or (a in ("A3","A4") and name=="P"):
                        expected,paid=ref["combo" if name=="final" else name]
                        require(top==expected,"Bad reference "+name)
                    else:
                        h,paid=ref[BASE]
                        require(set(top)<=set(paid) and list(map(doc,top))==list(map(doc,h)),"Wrong slots "+name)
                    if name=="final":
                        require(q["requested"]==paid,"Wrong primary requests")
                    m=measure(row,top,paid)
                    for k in totals[name]:
                        totals[name][k]+=m[k]
        checks=[]
        for e in ledger:
            scores={k:v/len(rows) for k,v in totals[e["name"]].items()}
            require(all(math.isclose(x,float(e[k]),rel_tol=0.,abs_tol=1.e-10) for k,x in scores.items()),"Ledger drift "+e["name"])
            checks.append(dict(seat=a,name=e["name"],kind=e["kind"],queries=len(rows),**scores))
        emit(HERE/("screen-"+a+".csv"),checks)
        print("Recomputed",a,len(checks),"exploration entries",flush=True)


if __name__=="__main__":
    inspect(sys.argv[1:])
