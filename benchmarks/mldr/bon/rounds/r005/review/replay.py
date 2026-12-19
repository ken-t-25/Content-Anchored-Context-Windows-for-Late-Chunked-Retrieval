"""Verify published predictions, rebuild controls and retain paired audit records."""
import csv
import gzip
import sys
from collections import defaultdict

from recheck import (HERE,RD,PREV,CODES,bon,previous,audit,read_lines,read,check,emit,
                     summarize,digest,LOCK,require,pretty,write_once)
from design import controls,verify_policy,measure,validate_input,doc,BASE,GRID
from panel import load_part, encode
from evaluate import load_method, REFERENCE
from mechanisms import identities

from design import diagnostics


def records(rd,a,stage):
    folder = (rd/"agents"/a/"artifacts/main-check" if stage=="explore"
              else rd/"review/raw/validation"/a)
    meta = read(folder/"metrics.json")
    require(meta["stage"]==stage and meta["split"]==digest(LOCK.read_bytes())
            and meta["submission"]==bon.candidate_id(rd,a),"Unpinned results for "+a)
    if stage=="validation":
        require(meta==read(rd/"review/validation.json")[a]
                and bon.slate_entry(rd,a)==read(rd/"review/validation-slate.json")["entries"][a],
                "Validation mismatch")
    return read_lines(folder,meta),meta


def verify_controls(stage,rows):
    prior = {r["method"]:r for r in csv.DictReader((PREV/"review"/(stage+"-metrics.csv")).open())}
    matching = {name:name for name in (*REFERENCE,"full+B","C3+B","K100","raw+B","closed","prior_gate")}
    matching.update(H="H",G="A6",P="A3",T="A4",Q="A5",gate3="G")
    for s in rows:
        if s["method"] in matching:
            p = prior[matching[s["method"]]]
            check(s,{k:float(p[k]) for k in s if k!="method"})


def replay(stage,pre=False):
    bon.main_only()
    bon.check_rules(RD)
    require(stage in ("explore","validation") and (not pre or stage=="explore"),"Unapproved use")
    previous()
    if not pre:
        from formulas import inspect as confirm
        audit()
        require((HERE/"constant.json").exists(),"Pre-register control before comparison")
    if stage=="validation":
        require(list(read(HERE/"validation.json"))==list(CODES),"Complete official review first")
    rows = load_part(stage)
    catalogue = identities()
    native = set(catalogue.values())
    old = {key:records(PREV,a,stage)[0] for a,key in
           (("A3","P"),("A4","T"),("A5","Q"),("A6","G"))}
    historic={key:load_method(bon.seat(PREV,a)/"submission") for key,a in (("T","A4"),("Q","A5"))}
    cur = {} if pre else {a:records(RD,a,stage) for a in CODES}
    methods = {a:load_method(bon.seat(RD,a)/"submission") for a in cur}
    identity = [(r["qid"],r["source"]) for r in rows]
    require(len(set(k[1] for k in identity))==len(rows),"Expected one query per source")
    for group in [*old.values(),*[v[0] for v in cur.values()]]:
        require([(r["qid"],r["source"]) for r in group]==identity,"Bad query-source order")
    gaps = [(i,j,row["x"]["raw"][b]-row["x"]["raw"][a])
            for i,row in enumerate(rows) for j,(a,b) in
            enumerate(zip(row["x"]["seeds"],row["x"]["seeds"][1:]))
            if row["x"]["raw"][b]>row["x"]["raw"][a]]
    write_once(HERE/(stage+"-order.json"),pretty(dict(n=len(rows),pairs=len(gaps),
              affected=len({i for i,j,v in gaps}),max_difference=max([0.]+[v for i,j,v in gaps]),
              first_pair=sum(j==0 for i,j,v in gaps),last_pair=sum(j==8 for i,j,v in gaps))))
    by = defaultdict(list)
    log = []
    for i,row in enumerate(rows):
        validate_input(row,catalogue)
        x, local, source, gold = row["x"],row["local"],row["source"],row["gold"]
        raw, seeds = x["raw"],x["seeds"]
        ref, slots = controls(x,local)
        require(all((x["near"][s][0]==s)==(catalogue[s][1]==0) for s in seeds),"Bad boundary proxy")
        for key,model in historic.items():
            # Verify frozen r004 predictions against the same authorized K scores.
            paid=model.plan(x)
            require(paid==ref[BASE][1],"Different r004 budget")
            top=model.rank(x,{c:local[c] for c in paid})
            require(list(map(doc,top))==list(map(doc,slots[:10])),"Different r004 slots")
            ref[key]=top,paid
        for key,orig in old.items():
            top,paid = ref[key]
            require(top==orig[i]["ranking"] and paid==orig[i]["requested"],"Policy drift "+key)
        baseline, k = ref[BASE]
        d = diagnostics(row,catalogue,ref,slots)
        for a, (output,meta) in cur.items():
            p = output[i]
            verify_policy(a,methods[a],row,p,ref,slots)
            ref[a] = p["ranking"],p["requested"]
        if cur:
            d.update(confirm(row,ref,slots,catalogue,native))
        for key,(top,paid) in ref.items():
            score = measure(row,top,paid)
            if key in cur:
                check(score,cur[key][0][i]["candidate"])
                for name in REFERENCE:
                    require(abs(cur[key][0][i][name]-by[name][-1]["ndcg10"])<1e-12,"Reference drift")
            by[key].append(score)
            if not pre:
                d["out"][key] = [top.index(gold)+1 if gold in top else 0,
                        score["doc10"],score["docs"],score["tokens"],top[0],
                        top!=baseline, set(top)!=set(baseline), doc(top[0]),
                        int(top[0] in seeds), catalogue[top[0]][1]==0]
        if not pre:
            log.append(encode(d))
    stats = [summarize(k,v,by["independent"]) for k,v in by.items()]
    verify_controls(stage,stats)
    for s in stats:
        if s["method"] in cur:
            check(s,cur[s["method"]][1]["metrics"]["candidate"])
    if pre:
        emit(HERE/"preflight.csv",stats)
        fixed = max((s for s in stats if s["method"] in GRID),key=lambda s:s["ndcg10"])
        write_once(HERE/"constant.json",pretty(dict(method=fixed["method"],grid=GRID,
                    selection="highest explore nDCG among seven fixed same-document weights",n=len(rows))))
        print("Explore constant",fixed["method"],fixed["ndcg10"])
    else:
        if stage=="explore":
            require([{k:str(v) for k,v in s.items()} for s in stats if s["method"] not in cur]
                    ==list(csv.DictReader((HERE/"preflight.csv").open())),"Changed preflight stats")
        emit(HERE/(stage+"-metrics.csv"),stats)
        write_once(HERE/"raw"/stage/"audit.jsonl.gz",gzip.compress(b"".join(log),mtime=0))
    print(stage, len(rows),"rows",len(stats),"columns incl. reference aliases")


if __name__=="__main__":
    arg, = sys.argv[1:]
    replay("explore" if arg=="preflight" else arg,arg=="preflight")
