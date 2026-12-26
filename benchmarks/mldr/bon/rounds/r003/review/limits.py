"""Evaluation-only upper bounds. Never expose relevance or these rows to a ranker."""
import gzip
import json
import sys
from collections import Counter
from math import log2

from recheck import bon, RD, HERE, CODES, emit, require
from design import fixed_pool, gaps, doc, GRID, BASE
from panel import load_part


def best_rank(row, fixed):
    gold = row["gold"]
    if gold not in fixed:
        return 0
    x = row["x"]
    same = [c for c in x["raw"] if c in fixed and doc(c)==row["source"]]
    same.sort(key=lambda c:2*x["raw"][c]+row["local"][c],reverse=True)
    return same.index(gold)+1


def points(rank):
    return 1/log2(1+rank) if 1<=rank<=10 else 0.


def limits(stage):
    bon.main_only()
    bon.check_rules(RD)
    require(stage in ("explore","validation"),"Wrong partition")
    rows = load_part(stage)
    counts = Counter()
    with gzip.open(HERE/"raw"/stage/"audit.jsonl.gz","rt",encoding="utf8") as stream:
        for row,line in zip(rows,stream,strict=True):
            info=json.loads(line)
            require(row["qid"]==info["qid"] and row["source"]==info["source"],"Misaligned label")
            data=info["out"]
            k=fixed_pool(row["x"],gaps(row["x"]))
            limit=best_rank(row,k)
            base=data[BASE][0]
            for key in (*CODES[:-1],*GRID):
                rank=data[key][0]
                require(not rank or 0<limit<=rank,"Inconsistent within-document order")
            if not limit:
                reason="outside_k" if info["reachable"] else "outside_neighborhood"
            elif limit>10:
                reason="same_source_beyond_10"
            elif limit>1:
                reason="same_source_blocks_first"
            elif base!=1:
                reason="other_source_blocks_first"
            else:
                reason="first"
            counts[reason]+=1
            counts["cannot_promote_to_first"]+=int(limit>1 or limit==0)
            counts["can_promote_to_first"]+=int(limit==1 and base!=1)
            counts["can_recover_top10"]+=int(0<limit<=10 and not base)
            counts["hit1_bound"]+=int(limit==1)
            counts["recall_bound"]+=int(0<limit<=10)
            counts["ndcg_bound"]+=points(limit)
            counts["base"]+=points(base)
            counts["hindsight_grid"]+=max(points(data[key][0]) for key in GRID)
            counts["hindsight_zero_or_full"]+=max(points(base),points(data["K0"][0]))
    for key in ("first","other_source_blocks_first","same_source_blocks_first","outside_k",
                "outside_neighborhood","same_source_beyond_10"):
        counts[key]+=0
    emit(HERE/(stage+"-limits.csv"),[dict(quantity=k,count_or_sum=v,per_query=v/len(rows))
            for k,v in sorted(counts.items())])
    print(stage,dict(counts))


if __name__=="__main__":
    limits(sys.argv[1])
