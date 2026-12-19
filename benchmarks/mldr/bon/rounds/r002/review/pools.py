"""Prespecified references. No query IDs, labels or unseen local scores enter ranking."""
from recheck import require


def source(chunk):
    return chunk.rsplit("_",1)[0]


def pool(x, name):
    seeds, raw = x["seeds"], x["raw"]
    keep = set(seeds)
    if name=="full":
        return list(raw)
    if name=="M":
        keep.update(c for c in raw if raw[c]>=raw[seeds[-1]]-.03)
    elif name=="R":
        other = [c for c in raw if c not in keep]
        keep.update(sorted(other,key=raw.get,reverse=True)[:4])
    elif name=="C3":
        for c in seeds[:3]:
            keep.update(x["near"][c])
    else:
        raise ValueError("Unknown pool")
    return [c for c in raw if c in keep]


def bonus(x):
    raw, seeds = x["raw"], x["seeds"]
    t = raw[seeds[-1]]
    highest = {}
    for c in seeds:
        d = source(c)
        highest[d] = max(highest.get(d, t),raw[c])
    return {c:3*max(0.,highest[source(c)]-t) for c in raw}


def rank(x, selected, local, reward, alpha=None):
    """Use average cosine for a frozen learned weight and original units otherwise."""
    if local is not None:
        require(set(selected)==set(local),"Check cost")
    scores = {}
    for c in selected:
        v = x["raw"][c]
        if local is None:
            base = 3*v
        elif alpha is None:
            base = 2*v+local[c]
        else:
            base = 3*((1-alpha)*v+alpha*local[c])
        scores[c] = base+(reward[c] if reward else 0)
    return sorted(scores,key=scores.get,reverse=True)[:10]


def conditions(x, local):
    """One-hop policies in corpus order. Expose only the paid subset in rank()."""
    rewards = bonus(x)
    for budget in ("full","M","R","C3"):
        used = pool(x,budget)
        paid = {c:local[c] for c in used}
        for suffix, value in (("",None),("+B",rewards)):
            yield budget+suffix,rank(x,used,paid,value),used
            if budget in ("full","M"):
                yield "raw_"+budget+suffix,rank(x,used,None,value),[]


def check_seat(a,x,local,ranking,requested,refs):
    paid = set(requested)
    require(set(ranking)<=paid or (a=="A5" and not paid), "Unrequested target")
    if a in ("A1","A2","A3","A6"):
        require(paid==set(refs["M"][1]),"Wrong M budget")
    if a=="A1":
        require(ranking==refs["M+B"][0],"Combination mismatch")
    if a=="A2":
        scores = bonus(x)
        by_doc = {source(c):v for c,v in scores.items()}
        second = (sorted(by_doc.values(),reverse=True)+[0])[1]
        common = pool(x,"M")
        def capped(c):
            return 2*x["raw"][c]+local[c]+min(scores[c],second+.09)
        expected = sorted(common,key=capped,reverse=True)[:10]
        if expected!=ranking:
            require(all(abs(capped(l)-capped(r))<1e-12 for l,r in zip(expected,ranking,strict=True)),
                    "Unexpected A2 cap")
    if a=="A3":
        protected = {source(c) for name in ("M","M+B") for c in refs[name][0]}
        require({source(c) for c in ranking}>=protected and ranking[0]==refs["M+B"][0][0],
                "Missing reserved source or changed head")
    if a=="A4":
        require(len(paid)==len(refs["R"][1]) and set(x["seeds"])<=paid,"Wrong quota")
        extra = [c for c in x["raw"] if c not in x["seeds"]]
        added = bonus(x)
        target = sorted(extra,key=lambda c:x["raw"][c]+added[c]/3,reverse=True)[:4]
        require(paid==set(x["seeds"])|set(target),"A4 priority mismatch")
        order = [c for c in x["raw"] if c in paid]
        require(ranking==rank(x,order,{c:local[c] for c in order},bonus(x)),"Wrong score")
    if a=="A6":
        keep = refs["M+B"][0]
        eligible = [c for c in x["raw"] if c in keep]
        raw = max(eligible,key=x["raw"].get)
        fused = max(eligible,key=lambda c:2*x["raw"][c]+local[c])
        ctx = max(eligible,key=local.get)
        leader = fused if source(fused) in {source(raw),source(ctx)} else raw
        require(ranking==[leader]+[c for c in keep if c!=leader],"Wrong head intervention")
    if a=="A5":
        best, second = x["seeds"][:2]
        active = x["raw"][best]-x["raw"][second] <= .025
        expected, used = refs["M+B" if active else "raw_M+B"]
        require(ranking==expected and paid==set(used),"Unexpected gate or off policy")
