"""Offline cost accounting and paired checks for the prefixed development panels."""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from analyze import OUT,N,paired,save

def read_csv(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def audit_checksums():
    rows=[]
    for p in sorted(OUT.rglob("*.zip")):
        rows.append(dict(file=p.relative_to(OUT).as_posix(),bytes=p.stat().st_size,
                         sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    save(OUT,"checksums.csv",rows)

def main():
    data=OUT/"evaluation"
    # Verify local copies against each other in addition to the live Colab SHA checks.
    for path in (OUT/"half").glob("block-*.json"):
        assert path.read_bytes()==(OUT/"neighbors"/path.name).read_bytes()
    r=json.loads((OUT/"smoke/run.json").read_bytes())
    s=json.loads((OUT/"smoke/summary.json").read_bytes())
    e=json.loads((OUT/"smoke/edits.json").read_bytes())
    assert r["mode"]=="cuda" and r["split"]=="train" and s["status"]=="complete"
    assert e["status"]=="verified"
    assert [x["operation"] for x in e["events"]]==["noop","replace","insert","delete","restore"]
    for x in e["events"][0]["refresh"].values():
        assert x["encoder_calls"]==x["rewritten_vectors"]==x["removed_vectors"]==0
    assert not e["events"][0]["next_query_pair_work"]["encoder_calls"]
    full=read_csv(data/"per_query_ndcg.csv")
    sample=[r for r in full if int(r["sample"])]
    costs=read_csv(data/"work.csv")
    assert len(costs)==len(sample)==N and len(full)==8350
    assert all(r["qid"]==t["qid"] and r["active"]==t["active"] for r,t in zip(costs,sample,strict=True))
    rows=[]
    for panel,items in [("dev",full),("sample",sample)]:
        active=np.array([bool(int(x["active"])) for x in items])
        # p * mean(delta) is the expected gain activating the same number of random queries.
        # Hold the observed activation rate fixed in the paired contrast.
        a=active.mean()
        def vec(key):
            return np.array([float(x[key]) for x in items])
        primary=["local_fusion","anchor_fusion"]
        extra=["hop_fusion","hop_directional"] if panel=="sample" else []
        cols={}
        for h in primary+extra:
            full_delta=vec(h)-vec("independent")
            gate_delta=vec(h+"_gate")-vec("independent")
            assert np.allclose(gate_delta,active*full_delta)
            cols[(h+"_gate","expected random at same rate")]=gate_delta-a*full_delta
        cols["local_fusion","anchor_fusion"]=vec("local_fusion")-vec("anchor_fusion")
        if panel=="sample":
            cols["hop_fusion","local_fusion"]=vec("hop_fusion")-vec("local_fusion")
            cols["hop_fusion_gate","local_fusion_gate"]=vec("hop_fusion_gate")-vec("local_fusion_gate")
            cols["hop_directional","hop_positive_gain"]=vec("hop_directional")-vec("hop_positive_gain")
        ci=paired(np.stack(list(cols.values()),axis=1))
        for (m,b),(lo,hi) in zip(cols,ci,strict=True):
            rows.append(dict(panel=panel,method=m,reference=b,n=len(items),delta=cols[m,b].mean(),lo=lo,hi=hi))
    save(data,"contrasts.csv",rows)
    stats=[]
    for name in ("pair","local"):
        for gated in (False,True):
            enabled=np.array([not gated or bool(int(t["active"])) for t in costs])
            elapsed=np.array([float(t[name+"_s"])*1000 for t in costs])
            tokens=np.array([int(t[name+"_tokens"]) for t in costs])
            stats.append(dict(context=name,gated=gated,queries=len(costs),calls_to_context=enabled.sum(),
                              mean_ms_enabled=elapsed[enabled].mean(),mean_ms_overall=(elapsed*enabled).mean(),
                              p95_ms_enabled=np.quantile(elapsed[enabled],.95),
                              tokens_per_query=(tokens*enabled).mean(),total_tokens=tokens[enabled].sum()))
    save(data,"costs.csv",stats)
    for k in ["candidates","candidate_hit","edges","skipped","order_diff","set_diff","local_windows"]:
        print(k,sum(int(row[k]) for row in costs))
    print("max_error",max(float(row["max_error"]) for row in costs))
    audit_checksums()

if __name__=="__main__":
    main()
