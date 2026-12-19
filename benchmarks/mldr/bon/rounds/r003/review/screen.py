"""Inspect archived exploration choices without invoking any screening code."""
import sys
from recheck import RD,HERE,bon,read,read_lines,emit,require,check
from design import controls,BASE,measure
from panel import load_part


def gate_check(name, refs, rows):
    outputs=[]
    for r,ref in zip(rows,refs,strict=True):
        outputs.append([measure(r,*ref[key]) for key in (BASE,"closed","combo")])
    if name=="random_rate":
        p=sum(a[2]["active"] for a in outputs)/len(rows)
    else:
        require(name=="random_tokens","Unknown random control")
        p=sum(a[2]["tokens"] for a in outputs)/sum(a[0]["tokens"] for a in outputs)
    return {key:sum(p*a[0][key]+(1-p)*a[1][key] for a in outputs)/len(rows)
            for key in ("ndcg10","recall10","hit1","tokens")}


def inspect(codes):
    bon.main_only()
    bon.check_rules(RD)
    rows=load_part("explore")
    refs=[controls(r["x"],r["local"]) for r in rows]
    for a in codes:
        seat=bon.seat(RD,a)
        checks=[]
        for e in read(seat/"artifacts/ledger.json"):
            if a=="A6" and e["name"] in ("random_rate","random_tokens"):
                scores=gate_check(e["name"],refs,rows)
                check(scores,{k:float(e[k]) for k in scores})
                checks.append(dict(seat=a,name=e["name"],queries=len(rows),**scores))
                continue
            folder=(seat/e["evidence"]).parent
            details=read_lines(folder,read(seat/e["evidence"]))
            total={k:0. for k in ("ndcg10","recall10","hit1","tokens")}
            control={"full":BASE,"zero":"K0","half":"K50"}.get(e["name"])
            if a=="A6":
                control={"always_open":BASE,"always_closed":"closed","r002_a5":"prior_gate",
                         "closed_seeds":"gate_keep","no_bonus":"gate_zero","final":"combo"}[e["name"]]
            for r,q,ref in zip(rows,details,refs,strict=True):
                require((r["qid"],r["source"])==(q["qid"],q["source"]),"Wrong query ordering")
                top,paid=q["ranking"],q["requested"]
                if a=="A6":
                    require((top,paid)==ref[control],"Different gate policy")
                else:
                    require(paid==ref[BASE][1] and set(top)<=set(paid),"Not the K shortlist")
                if control:
                    require(top==ref[control][0],"Different control")
                m=measure(r,top,paid)
                for k in total:
                    total[k]+=m[k]
            scores={k:v/len(rows) for k,v in total.items()}
            check(scores,{k:float(e[k]) for k in total})
            checks.append(dict(seat=a,name=e["name"],queries=len(details),**scores))
        emit(HERE/("screen-"+a+".csv"),checks)
        print("Recomputed",a,len(checks),"exploration entries",flush=True)


if __name__=="__main__":
    inspect(sys.argv[1:])
