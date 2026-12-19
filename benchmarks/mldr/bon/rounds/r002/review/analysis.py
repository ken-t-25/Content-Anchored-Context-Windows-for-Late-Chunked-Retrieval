"""r002 paired evaluation of frozen outputs and budget-by-bonus controls."""
import csv
import gzip
import itertools
import json
import sys
from collections import Counter

import numpy as np

from recheck import (bon, HERE, RD, PREV, LOCK, CODES, digest, emit, check, metrics, read, read_lines,
                     require, previous, summarize, audit, write_once, pretty)
from evaluate import REFERENCE, reference, interval, load_method
from panel import load_part, encode
from contrasts import breakdown, vector
from mechanisms import identities
from pools import conditions, source, check_seat, rank, bonus


def paired_stat(a,b,items,sources,key):
    v = vector(items[a],key)-vector(items[b],key)
    low,high = interval(v,sources)
    return dict(method=a,reference=b,metric=key,delta=v.mean(),ci_low=low,ci_high=high,
                higher=int((v>0).sum()),lower=int((v<0).sum()))


def item(row, top, paid):
    m = metrics(row,top,paid)
    d = [source(c) for c in top]
    m.update(doc10=int(row["source"] in d),doc1=int(row["source"]==d[0]),
             docs=len(set(d)),other_same=d.count(row["source"])-int(m["recall10"]))
    return m


def prior_records(stage,a):
    p = PREV/"review/raw/validation"/a if stage=="validation" else PREV/"agents"/a/"artifacts/main-check"
    rec = read(p/"metrics.json")
    require(rec["stage"]==stage and rec["submission"]==bon.candidate_id(PREV,a)
            and rec["split"]==digest(LOCK.read_bytes()),"Prior submission mismatch")
    return read_lines(p,rec)


def candidates(stage):
    if stage=="validation":
        require((HERE/"validation.json").is_file(),"Validation not yet completed")
        frozen = read(HERE/"validation-slate.json")["entries"]
        require(list(frozen)==list(CODES),"Slate mismatch")
        reports = read(HERE/"validation.json")
    out = {}
    for a in CODES:
        p = (RD/"agents"/a/"artifacts/main-check" if stage=="explore" else HERE/"raw/validation"/a)
        rec = read(p/"metrics.json")
        if stage=="validation":
            require(rec==reports[a] and frozen[a]==bon.slate_entry(RD,a),"Frozen identity mismatch")
        require(rec["stage"]==stage and rec["submission"]==bon.candidate_id(RD,a)
                and rec["split"]==digest(LOCK.read_bytes()),"Submission mismatch")
        out[a] = read_lines(p,rec)
    return out


def check_row(row,catalog):
    x = row["x"]
    union = set()
    for s in x["seeds"]:
        d, i = catalog[s]
        require(s in x["near"][s] and all(catalog[c][0]==d and abs(catalog[c][1]-i)<=1
                for c in x["near"][s]),"Neighbor mismatch")
        union.update(x["near"][s])
    require(catalog[row["gold"]][0]==row["source"] and len(set(x["seeds"]))==10,"Label or seed mismatch")
    require(set(x["raw"])==set(x["tokens"])==set(row["signatures"])==set(row["local"])==union,"Pool mismatch")
    require(all(np.isfinite(z) for f in (x["raw"],row["local"]) for z in f.values()),"Bad scores")


def aggregate(stage,controls_only=False):
    previous()
    if controls_only:
        require(stage=="explore","Only exploration preregistration")
    else:
        audit()
    cur = {} if controls_only else candidates(stage)
    data = load_part(stage)
    catalog = identities()
    src = [r["source"] for r in data]
    require(len(src)==len(set(src)),"Expected one query per source")
    old = {a:prior_records(stage,a) for a in ("A4","A5","A3")}
    oof = None
    if stage=="explore":
        d = PREV/"agents/A2/artifacts/cv01"
        oof = read_lines(d,read(d/"metrics.json"))
        model = load_method(PREV/"agents/A2/submission")
    for rs in [*cur.values(),*old.values(),*([oof] if oof else [])]:
        require([(r["qid"],r["source"]) for r in rs]==[(r["qid"],r["source"]) for r in data],
                "Unpaired qid or source")
    by = {}
    details = []
    missed = Counter()
    for i,row in enumerate(data):
        check_row(row,catalog)
        x, local, gold = row["x"],row["local"],row["gold"]
        refs = {b:reference(b,x,local) for b in REFERENCE}
        refs.update({k:(top,paid) for k,top,paid in conditions(x,local)})
        require(refs["full"]==refs["cos10"] and refs["C3"]==refs["cos3"],"Cosine control mismatch")
        for ref,key in (("full+B","A4"),("M","A5")):
            prev = old[key][i]
            require(refs[ref][0]==prev["ranking"] and set(refs[ref][1])==set(prev["requested"]),
                    "Incorrect r001 reconstruction")
        refs["r1gate"] = (old["A3"][i]["ranking"],old["A3"][i]["requested"])
        if oof:
            all_ids = list(x["raw"])
            scoped = {c:local[c] for c in all_ids}
            alpha = oof[i]["linear"]["alpha"]
            require(model.blend(x,scoped,alpha)==oof[i]["linear"]["ranking"],"OOF mismatch")
            fitted = model.weight(model.features(x,scoped),model.frozen())
            require(model.blend(x,scoped,fitted)==oof[i]["full"]["ranking"],"Frozen fit mismatch")
            for label,weight in (("oof",alpha),("fit",fitted)):
                refs[label] = (model.blend(x,scoped,weight), all_ids)
                refs[label+"+B"] = (rank(x,all_ids,scoped,bonus(x),weight),all_ids)
        for a,records in cur.items():
            pred = records[i]
            top,paid = pred["ranking"],pred["requested"]
            check_seat(a,x,local,top,paid,refs)
            check(pred["candidate"],metrics(row,top,paid))
            refs[a]=(top,paid)
            if a=="A5":
                refs["gate_noB"] = refs["M" if paid else "raw_M"]
                refs["gate_ind"] = refs["M+B" if paid else "independent"]
            if a=="A4":
                order = [c for c in x["raw"] if c in set(paid)]
                refs["A4_noB"] = (rank(x,order,{c:local[c] for c in order},None),order)
        entry = dict(qid=row["qid"],source=row["source"],scores={},
                     span=x["raw"][x["seeds"][0]]-x["raw"][x["seeds"][-1]],
                     source_leads=(source(x["seeds"][0])==row["source"]))
        for name,(top,paid) in refs.items():
            m = item(row,top,paid)
            by.setdefault(name,[]).append(m)
            entry["scores"][name] = dict(rank=top.index(gold)+1 if gold in top else 0,
                                        docs=m["docs"],doc10=m["doc10"],tokens=m["tokens"],
                                        paid_positive=gold in paid,head=top[0])
        for rs in cur.values():
            for b in REFERENCE:
                require(abs(rs[i][b]-by[b][-1]["ndcg10"])<1e-12,"Control mismatch")
        details.append(encode(entry))
        base = gold in x["seeds"]
        hit = gold in refs["full+B"][0]
        missed["absent_original"] += int(not base)
        missed["outside_pool"] += int(gold not in x["raw"])
        missed["full_doc_rescued"] += int(hit and not base)
        for k in ("M","R","C3"):
            allowed = set(refs[k][1])
            found = gold in refs[k+"+B"][0]
            missed[k+"_missing_full_rescue"] += int(hit and not base and not found)
            missed[k+"_unrequested_full_rescue"] += int(hit and not base and gold not in allowed)
            missed[k+"_rescued"] += int(found and not base)
            missed[k+"_outside"] += int(gold not in allowed)
    summary = [summarize(name,vals,by["independent"]) for name,vals in by.items()]
    for s in summary:
        if s["method"] in cur:
            a = s["method"]
            p = RD/"agents"/a/"artifacts/main-check" if stage=="explore" else HERE/"raw/validation"/a
            check(s,read(p/"metrics.json")["metrics"]["candidate"])
    if controls_only:
        emit(HERE/"control-check.csv",summary)
        print("Verified r001 controls and full/fold weights on",len(src))
        return
    emit(HERE/(stage+"-metrics.csv"),summary)
    write_once(HERE/(stage+"-pool-loss.json"),pretty(dict(missed)))
    write_once(HERE/"raw"/stage/"diagnostics.jsonl.gz",gzip.compress(b"".join(details),mtime=0))
    print(stage,len(src),"rows,",len(by),"methods incl. duplicate controls",flush=True)
    compare(stage,by,src)


def compare(stage,by,sources):
    main = [("full+B","full"),("M+B","M"),("R+B","R"),("C3+B","C3"),
            ("M+B","full+B"),("R+B","full+B"),("C3+B","full+B"),
            ("M+B","R+B"),("M+B","C3+B"),("M+B","independent"),
            ("raw_full+B","raw_full"),("raw_M+B","raw_M"),
            ("full+B","raw_full+B"),("M+B","raw_M+B"),("raw_M+B","independent"),
            ("raw_full+B","independent"),("M","raw_M"),("full","raw_full"),
            ("A4","R+B"),("A4","full+B"),("A4","A4_noB"),("A4_noB","R"),
            ("A4","raw_full+B"),("A5","r1gate"),("A5","rrf3"),("A5","raw_full+B"),
            ("A5","raw_M+B"),("A5","gate_noB"),("A5","gate_ind"),("A5","A4_noB")]
    if stage=="explore":
        main.extend([("oof+B","oof"),("oof+B","full+B"),("fit+B","fit"),("fit+B","full+B")])
    for a in CODES:
        for b in (*REFERENCE,"M","full+B","M+B","R+B","C3+B"):
            if (a,b) not in main:
                main.append((a,b))
    main.extend((a,b) for b,a in itertools.combinations(CODES,2))
    rows = [breakdown(a,b,by[a],by[b],sources) for a,b in main]
    if stage=="validation":
        controls = read(HERE/"validation-pairs.json")
        for a, report in read(HERE/"validation.json").items():
            for b,m in report["paired_ndcg10"].items():
                controls.append(dict(method=a,reference=b,delta_ndcg10=m["delta"],ci95=m["ci95"]))
        for pair in controls:
            p, = [r for r in rows if (r["method"],r["reference"])==(pair["method"],pair["reference"])]
            require(np.allclose([p["delta"],p["ci_low"],p["ci_high"]],
                                [pair["delta_ndcg10"],*pair["ci95"]],atol=1e-12,rtol=0),"Inconsistent pair")
    emit(HERE/(stage+"-pairs.csv"),rows)
    effects = []
    for name in ("M","R","C3"):
        for key in ("ndcg10","recall10","doc10","docs","hit1"):
            local = vector(by[name+"+B"],key)-vector(by[name],key)
            full = vector(by["full+B"],key)-vector(by["full"],key)
            interaction = local-full
            lo,hi = interval(interaction,sources)
            effects.append(dict(budget=name,metric=key,bonus_effect=local.mean(),
                     full_bonus_effect=full.mean(),interaction=interaction.mean(),ci_low=lo,ci_high=hi))
    emit(HERE/(stage+"-interaction.csv"),effects)
    checks = [("M+B","M"),("M+B","full+B"),("M+B","R+B"),("M+B","C3+B"),
              ("M+B","raw_M+B"),("A4","R+B"),("A5","r1gate"),("A5","rrf3")]
    checks.extend((a,"M+B") for a in CODES[1:])
    emit(HERE/(stage+"-secondary.csv"),[paired_stat(a,b,by,sources,k) for a,b in checks
                                       for k in ("doc10","docs","hit1","recall10")])
    gate = []
    for metric in ("tokens","active"):
        p = vector(by["A5"],metric).mean()/vector(by["M+B"],metric).mean()
        expected = p*vector(by["M+B"],"ndcg10")+(1-p)*vector(by["raw_M+B"],"ndcg10")
        d = vector(by["A5"],"ndcg10")-expected
        lo,hi = interval(d,sources)
        gate.append(dict(match=metric,p=p,expected_ndcg=expected.mean(),delta=d.mean(),ci_low=lo,ci_high=hi))
    emit(HERE/(stage+"-gate.csv"),gate)
    print("Completed",stage,len(rows),"nDCG contrasts",flush=True)


if __name__=="__main__":
    bon.main_only()
    bon.check_rules(RD)
    flag, = sys.argv[1:]
    require(flag in ("preflight","explore","validation"),"Unsupported stage")
    aggregate("explore" if flag=="preflight" else flag, flag=="preflight")
