"""Post hoc only. Identify the source positions of rare A5 changes without tuning."""
from collections import Counter
import gzip
import json
from math import comb
from recheck import bon,RD,PREV,HERE,require,emit
from mechanisms import identities
from panel import load_part


def exact_sign(up,down):
    """Two-sided exact binomial test restricted to discordant Hit@1 events."""
    n=up+down
    if not n:
        return ""
    return min(1.,2*sum(comb(n,j) for j in range(min(up,down)+1))/2**n)


def inspect(stage,ids):
    require(stage in ("explore","validation") and (HERE/"validation.json").exists(),"Review frozen slate first")
    with gzip.open(HERE/"raw"/stage/"audit.jsonl.gz","rt",encoding="utf8") as stream:
        info=[json.loads(line) for line in stream]
    rows=load_part(stage)
    if stage=="explore":
        with gzip.open(bon.seat(PREV,"A4")/"artifacts/rankings.jsonl.gz","rt",encoding="utf8") as stream:
            history=[json.loads(line) for line in stream]
        require([r["qid"] for r in history]==[r["qid"] for r in rows],"Wrong historical OOF order")
    tags=("all","to_opening","from_opening","body_to_body","gold_body","gold_opening")
    moves={t:Counter() for t in tags}
    for i,(r,q) in enumerate(zip(info,rows,strict=True)):
        require(r["qid"]==q["qid"],"Identity")
        v=r["out"]
        a,b=v["H"][4],v["A5"][4]
        if a==b:
            continue
        x,y=ids[a],ids[b]
        require(x[0]==y[0] and q["x"]["raw"][a]>q["x"]["raw"][b] and
                q["local"][a]>q["local"][b],"A5 must challenge strict common winner")
        direction="from_opening" if x[1]==0 else "to_opening" if y[1]==0 else "body_to_body"
        won=q["gold"]==b
        lost=q["gold"]==a
        prev=(history[i]["ranks"]["OOF"][0]==q["gold"] if stage=="explore" else v["T"][0]==1)
        novel=won and not (prev or v["P"][0]==1 or v["Q"][0]==1)
        for t in ("all",direction,"gold_opening" if r["first_gold"] else "gold_body"):
            m=moves[t]
            m["changed"]+=1
            m["won"]+=won
            m["lost"]+=lost
            m["neither"]+=not(won or lost)
            m["new_vs_PTQ"]+=novel
            m["new_when_gate_open"]+=novel and r["on"]
            m["new_adjacent"]+=novel and abs(x[1]-y[1])==1
            m["new_from_opening"]+=novel and x[1]==0
            m["new_already_A6"]+=novel and v["A6"][0]==1
            m["lost_when_gate_open"]+=lost and r["on"]
            m["lost_held_by_A6"]+=lost and v["A6"][0]==1
    emit(HERE/(stage+"-a5-swaps.csv"),[dict(group=t,**m,sign_p=exact_sign(m["won"],m["lost"]))
                                      for t,m in moves.items() if m])
    print(stage,"post hoc from opening",moves["from_opening"],"all",moves["all"])


if __name__=="__main__":
    bon.main_only()
    bon.check_rules(RD)
    catalog=identities()
    for tag in ("explore","validation"):
        inspect(tag,catalog)
