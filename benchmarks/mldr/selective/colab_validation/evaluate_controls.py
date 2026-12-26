"""Evaluate the matched-candidate experiment and account for warm updates and query cost."""
from collections import Counter,defaultdict
import csv,json,zipfile
import numpy as np
from validation_scores import (
    DIR,DEST,sha,save,measure,merge,rank,load_data,unpack,candidates,token_window,
    RAD,BLOCK,KS,TIMED,COUNT)
from evaluate_validation import tables

CONTROL_SHA="fde3644b41a37a2c5754e06e1e02b75e6473301b73f2b7ea1ccc9baa592b2be7"
def artifact(name):
    with np.load(DIR/"controls"/(name+".npz"),allow_pickle=False) as x:
        return json.loads(x["data"].item())

def matched(controls):
    idx,loc,qs,base,md,panel=load_data()
    r=artifact("random")
    assert r["info"]["encoder"]==base["encoder"] and r["info"]["runtime"]["device"]=="cuda"
    assert r["info"]["split"]=="train" and r["info"]["mode"]=="controls"
    rows={qid:keys for qid,_,keys in controls["rows"]}
    excluded=set(controls["excluded"])
    assert rows.keys()==r["scores"].keys()
    assert (set(rows)|excluded)=={q["query_id"] for q in qs[:RAD]} and not set(rows)&excluded
    near=panel["neighborhoods"]
    sizes=dict(zip(panel["ids"],panel["sizes"],strict=True))
    data=defaultdict(list)
    audit=[]
    for i in range(0,RAD,BLOCK):
        chunk=unpack(panel,loc,"main",i)
        for j,row in enumerate(chunk,i):
            q=qs[j]
            qid=q["query_id"]
            if qid in excluded:
                continue
            a=panel["rows"][j][2]
            actual=candidates(a,near,loc,3)
            alt,scores,tokens=r["scores"][qid]
            assert rows[qid]==alt and len(actual)==len(alt)==len(set(alt))
            assert set(actual)&set(alt)==set(actual)&set(a)==set(alt)&set(a)
            assert Counter(loc[c][0] for c in actual)==Counter(loc[c][0] for c in alt)
            score=dict(zip(alt,scores,strict=True))
            for c in set(alt)&set(actual):
                assert abs(score[c]-row["local"][c])<1e-4
            data["independent"].append(measure(q,a))
            data["nonadjacent"].append(measure(q,merge(a,rank(alt,score))))
            data["k3"].append(measure(q,merge(a,rank(actual,row["local"]))))
            audit.append(dict(qid=qid,windows=len(actual),replacements=len(set(alt)-set(actual)),
                         adjacent_tokens=sum(token_window(near[c],c,sizes) for c in actual),random_tokens=tokens))
    assert len(audit)==len(rows)
    m,ci=tables("matched",data,[("k3","nonadjacent")])
    save(DEST,"matched.csv",m)
    save(DEST,"matched_bootstrap.csv",ci)
    save(DEST,"matched_inputs.csv",audit)
    print("Matched",len(audit),"exclusions",len(excluded),"total substitutions",sum(a["replacements"] for a in audit),
          "tokens",np.mean([a["adjacent_tokens"] for a in audit]),np.mean([a["random_tokens"] for a in audit]))
    print([(t["method"],round(t["ndcg10"],6),round(t["recall10"],6)) for t in m])

def cost_model(controls):
    fields="source method position event chunks build_ms ms tokens writes removals calls rebuild_checked replacement_delta".split()
    events=[dict(zip(fields,row,strict=True)) for k in range(10,61,10) for row in artifact(f"edits{k:02d}")]
    assert len(events)==60*3*3*3
    assert len({(r["method"],r["source"],r["position"],r["event"]) for r in events})==len(events)
    assert {r["source"] for r in events}=={s for s,_,_ in controls["edits"]}
    assert sum(t["rebuild_checked"] for t in events)==162
    for r in events:
        assert r["ms"]>0 and r["build_ms"]>0
        assert r["removals"]==int(r["event"]=="delete")
    save(DEST,"events.csv",events)
    stats=[]
    for name in ("naive","local_contextual","anchor"):
        for op in ("all","replace","insert","delete"):
            sample=[r for r in events if r["method"]==name and op in ("all",r["event"])]
            def avg(field):
                return float(np.mean([r[field] for r in sample]))
            stats.append(dict(method=name,event=op,n=len(sample),build_ms_doc=avg("build_ms"),mean_ms=avg("ms"),
                    p95_ms=np.quantile([s["ms"] for s in sample],.95),tokens=avg("tokens"),writes=avg("writes"),
                    calls=avg("calls"),checked=sum(r["rebuild_checked"] for r in sample)))
    save(DEST,"edits.csv",stats)
    summaries={v["method"]:v for v in stats if v["event"]=="all"}
    print("Updates",[(k,round(r["build_ms_doc"],2),round(r["mean_ms"],2),round(r["tokens"],2)) for k,r in summaries.items()])
    print("Variable replacement lengths",sum(r["replacement_delta"]!=0 for r in events if r["method"]=="naive" and r["event"]=="replace"))
    with (DEST/"costs.csv").open() as f:
        ms={int(r["k"]):float(r["mean_ms"]) for r in csv.DictReader(f)}
    assert len(ms)==len(KS)
    # One build per source and nine edits per source. The base query/search path is common.
    # Give both stored dual-index alternatives a zero-cost second search as a lower bound.
    ref=summaries["naive"]
    workloads=[]
    crossings=[]
    for hit in (0,.5,.9):
        for rename,second in [("dual_local","local_contextual"),("dual_anchor","anchor")]:
            add=summaries[second]
            for k in (3,5,10):
                for search in (0.,1.,5.):
                    marginal=ms[k]*(1-hit)-search
                    crossings.append(dict(method=f"k{k}",against=rename,ideal_cache_hit=hit,second_search_ms=search,
                              q_per_edit_including_build=(add["mean_ms"]+add["build_ms_doc"]/9)/marginal if marginal>0 else "unbounded",
                              q_per_edit_warm_only=add["mean_ms"]/marginal if marginal>0 else "unbounded"))
        for ratio in (.1,1,10,100,1000):
            for key in ("independent","k3","k5","k10","dual_local","dual_anchor"):
                second={"dual_local":"local_contextual","dual_anchor":"anchor"}.get(key)
                build=ref["build_ms_doc"]+(summaries[second]["build_ms_doc"] if second else 0)
                edit=ref["mean_ms"]+(summaries[second]["mean_ms"] if second else 0)
                query=ms[int(key[1:])]*(1-hit) if key.startswith("k") else 0
                workloads.append(dict(method=key,queries_per_edit=ratio,ideal_cache_hit=hit,indexes=1+int(bool(second)),
                            initial_build_ms_doc=build,refresh_ms_edit=edit,extra_ms_query=query,
                            ms_per_edit_excluding_common_search=build/9+edit+query*ratio))
    save(DEST,"workloads.csv",workloads)
    save(DEST,"breakeven.csv",crossings)

if __name__=="__main__":
    assert __debug__
    DEST.mkdir(exist_ok=True)
    data=DIR/"mldr-controls.zip"
    assert sha(data.read_bytes())==CONTROL_SHA
    with zipfile.ZipFile(data) as z:
        ctrl=json.loads(z.read("input.json"))
    matched(ctrl)
    cost_model(ctrl)
