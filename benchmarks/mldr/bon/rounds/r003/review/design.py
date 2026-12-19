"""r003 control policies, independent checks of final rewards and request routing."""
from math import isfinite
from recheck import require, metrics
from evaluate import REFERENCE, reference

GRID = {"K0":0., "K25":.25, "K50":.5, "K75":.75, "K100":1., "K125":1.25, "K150":1.5}
BASE = "K100"


def doc(c):
    return c.rsplit("_", 1)[0]


def gaps(x):
    d, s = x["raw"], x["seeds"]
    return {j:max(0.,max(d[c] for c in s if doc(c)==j)-d[s[-1]]) for j in {doc(c) for c in s}}


def fixed_pool(x, g):
    raw, seeds = x["raw"], x["seeds"]
    extra = [c for c in raw if c not in seeds]
    extra.sort(key=lambda c:raw[c]+g[doc(c)],reverse=True)
    return list(seeds)+extra[:4]


def ranked(x, scope, local, extra):
    domain = set(scope)
    ordered = [c for c in x["raw"] if c in domain]
    require(set(extra)=={doc(c) for c in scope} and all(isfinite(v) for v in extra.values()),
            "Invalid document adjustments")
    require(local is None or set(local)==domain, "Wrong local scores")
    def score(c):
        raw = x["raw"][c]
        value = (3*raw if local is None else 2*raw+local[c])+extra[doc(c)]
        require(isfinite(value),"Invalid score")
        return value
    return sorted(ordered,key=score,reverse=True)[:10]


def controls(x, local):
    raw, seeds = x["raw"],x["seeds"]
    ref = {k:reference(k,x,local) for k in REFERENCE}
    g = gaps(x)
    k = fixed_pool(x,g)
    m = [c for c in raw if c in seeds or raw[c]>=raw[seeds[-1]]-.03]
    on = raw[seeds[0]]-raw[seeds[1]]<=.025
    def policy(ids, coefficient=1., use=True):
        paid = {c:local[c] for c in ids} if use else None
        bump = {d:coefficient*(3*v) for d,v in g.items()}
        return ranked(x,ids,paid,bump),ids if use else []
    ref.update({name:policy(k,v) for name,v in GRID.items()})
    ref["C3+B"] = policy(ref["cos3"][1])
    ref["full+B"] = policy(list(raw))
    ref["raw+B"] = policy(list(raw),use=False)
    ref["M+B"] = policy(m)
    ref["closed"] = policy(m,use=False)
    ref["prior_gate"] = ref["M+B" if on else "closed"]
    ref["combo"] = ref[BASE if on else "closed"]
    ref["gate_zero"] = ref["K0"] if on else policy(m,0.,False)
    ref["gate_keep"] = ref[BASE if on else "independent"]
    return ref


def verify_policy(a, module, row, pred, ref):
    top, paid = pred["ranking"], pred["requested"]
    if a=="A6":
        require((top,paid)==ref["combo"],"Incorrect fixed combination or gate")
        return
    require(paid==ref[BASE][1],a+" did not request the exact K inputs")
    x = row["x"]
    local = {c:row["local"][c] for c in paid}
    bonus = module.rewards(x,local)
    require(isinstance(bonus,dict) and local=={c:row["local"][c] for c in paid},"Invalid rewards interface")
    require(top==ranked(x,paid,local,bonus),a+" order not explained by per-source adjustment")


def validate_input(row, ids):
    x = row["x"]
    seeds,raw = x["seeds"],x["raw"]
    require(len(set(seeds))==len(seeds)==10 and ids[row["gold"]][0]==row["source"],"Invalid qrel")
    # Saved global seed order is authoritative. Record roundoff in the separate panel scores.
    require(max(raw[b]-raw[a] for a,b in zip(seeds,seeds[1:]))<=1e-6,
            "Seed order materially inconsistent with panel")
    union=set()
    for seed in seeds:
        d,i = ids[seed]
        near = x["near"][seed]
        require(seed in near and all(ids[c][0]==d and abs(ids[c][1]-i)<=1 for c in near),"Foreign neighbor")
        union.update(near)
    require(set(raw)==set(row["local"])==union==set(row["signatures"])==set(x["tokens"]),"Incomplete pool")
    require(all(isfinite(v) for r in (raw,row["local"]) for v in r.values()),"Invalid scores")


def measure(row,top,paid):
    m = metrics(row,top,paid)
    ds = [doc(c) for c in top]
    m.update(doc10=int(row["source"] in ds), doc1=int(row["source"]==ds[0]),
             docs=len(set(ds)),other_same=ds.count(row["source"])-int(m["recall10"]))
    return m
