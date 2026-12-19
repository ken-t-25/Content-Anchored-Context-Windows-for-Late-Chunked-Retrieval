"""Descriptive diagnostics for the one locked r001 comparison. No tuning."""
from itertools import combinations
from math import isclose

import numpy as np

from audit_replays import HERE, REFERENCE, audit, emit, metrics, read, require
from evaluate import interval


def vector(rows, key):
    return np.asarray([x[key] for x in rows],dtype=float)


def breakdown(name, ref, left, right, sources):
    x, y = vector(left,"ndcg10"), vector(right,"ndcg10")
    d = x-y
    lo,hi = interval(d, sources)
    joint = (x>0)&(y>0)
    rescued, lost = (x>0)&(y==0), (x==0)&(y>0)
    keep = float(d[joint].sum()/len(d))
    extra = float(d[rescued|lost].sum()/len(d))
    require(isclose(keep+extra, float(d.mean()), abs_tol=1e-12), "Decomposition mismatch")
    return dict(method=name, reference=ref, delta=d.mean(), ci_low=lo, ci_high=hi,
                improved=int((d>0).sum()), worsened=int((d<0).sum()), equal=int((d==0).sum()),
                rescued=int(rescued.sum()), lost=int(lost.sum()), rank_contribution=keep,
                coverage_contribution=extra, to_first=int(((x==1)&(y<1)).sum()),
                from_first=int(((x<1)&(y==1)).sum()),
                delta_tokens=float((vector(left,"tokens")-vector(right,"tokens")).mean()))


def controls(panel, k):
    # Fixed, untuned CosK. Retain all seeds, expand the first k (k=0 pays for seeds).
    records = []
    for row in panel:
        x = row["x"]
        pool = set(x["seeds"])
        for s in x["seeds"][:k]:
            pool.update(x["near"][s])
        paid = [c for c in x["raw"] if c in pool]
        top = sorted(paid, key=lambda c:2*x["raw"][c]+row["local"][c], reverse=True)[:10]
        records.append(metrics(row, top, paid))
    return records


def matched(name, stats, fixed, sources):
    # Linear interpolation is the expectation of a query-independent random mixture.
    # This comparison is descriptive. The budget itself is measured on this panel.
    target = vector(stats[name],"tokens").mean()
    levels = {k:vector(v,"tokens").mean() for k,v in fixed.items()}
    low = max((k for k in fixed if levels[k] <= target),key=levels.get)
    high = min((k for k in fixed if levels[k] >= target),key=levels.get)
    p = (target-levels[low])/(levels[high]-levels[low]) if low!=high else 0.
    left, right = vector(fixed[low],"ndcg10"), vector(fixed[high],"ndcg10")
    mix = (1-p)*left+p*right
    d = vector(stats[name],"ndcg10")-mix
    lo, hi = interval(d, sources)
    return dict(method=name, basis="mean_tokens", target=target, lower=low, upper=high, p_upper=p,
                expected_ndcg=mix.mean(), delta=d.mean(), ci_low=lo, ci_high=hi)


def diagnostics():
    rows, stats = audit("validation", [])
    sources = [r["source"] for r in rows]
    pairs = []
    for b,a in combinations(stats,2):
        pairs.append(breakdown(a,b,stats[a],stats[b],sources))
    official = read(HERE/"validation-pairs.json")
    for a, v in read(HERE/"validation.json").items():
        for b, m in v["paired_ndcg10"].items():
            official.append(dict(method=a,reference=b,ci95=m["ci95"],delta_ndcg10=m["delta"]))
    for pair in official:
        v, = [p for p in pairs if (p["method"],p["reference"]) == (pair["method"],pair["reference"])]
        require(np.allclose([v["delta"],v["ci_low"],v["ci_high"]],
                            [pair["delta_ndcg10"],*pair["ci95"]],atol=1.e-12,rtol=0),
                "Inconsistent paired evidence")
    emit(HERE/"comparisons.csv", pairs)
    base = vector(stats["independent"],"ndcg10")
    ranges = {"absent":base==0,"rank_1":base==1,"rank_2_10":(base>0)&(base<1)}
    group = []
    for a, data in stats.items():
        diff = vector(data,"ndcg10")-base
        for part, ix in ranges.items():
            group.append(dict(method=a,independent=part,n=int(ix.sum()),
                              improved=int((diff[ix]>0).sum()),worsened=int((diff[ix]<0).sum()),
                              mean_delta=diff[ix].mean(), contribution=diff[ix].sum()/len(rows),
                              active=vector(data,"active")[ix].mean(),tokens=vector(data,"tokens")[ix].mean(),
                              pool_contains=sum(row["gold"] in row["x"]["raw"] for row,v in zip(rows,ix) if v)))
    emit(HERE/"by-initial-rank.csv",group)
    zero = {"independent":stats["independent"]}
    fixed = {**zero, **{"cos"+str(k):controls(rows,k) for k in range(11)}}
    require(all(fixed[b] == stats[b] for b in ("cos3","cos10")), "CosK mismatch")
    emit(HERE/"fixed-cost.csv", [dict(method=a, **{k:vector(v,k).mean() for k in v[0]})
                                for a,v in fixed.items()])
    budget = []
    if "A3" in stats:
        budget.append(matched("A3", stats, {**zero,"cos3":stats["cos3"]}, sources))
        p = vector(stats["A3"],"active").mean()
        random = (1-p)*base+p*vector(stats["cos3"],"ndcg10")
        d = vector(stats["A3"],"ndcg10")-random
        lo, hi = interval(d,sources)
        budget.append(dict(method="A3",basis="trigger_rate",target=p,lower="independent",
                          upper="cos3",p_upper=p,expected_ndcg=random.mean(),delta=d.mean(),
                          ci_low=lo,ci_high=hi))
        # Matched diagnostic only. Cutoff uses just the number of activations and raw gaps.
        def gap(i):
            x = rows[i]["x"]
            return x["raw"][x["seeds"][0]]-x["raw"][x["seeds"][1]]
        count = int(vector(stats["A3"],"active").sum())
        ix = set(sorted(range(len(rows)),key=gap)[:count])
        same_rate = [stats["cos3" if i in ix else "independent"][i] for i in range(len(rows))]
        emit(HERE/"matched-gap.csv",[breakdown("A3","gap_same_rate",stats["A3"],same_rate,sources)])
    if "A5" in stats:
        budget.append(matched("A5",stats,fixed,sources))
        extra = {"raw4":[], "seed_order":[]}
        for i,r in enumerate(rows):
            x = r["x"]
            seeds, raw = x["seeds"],x["raw"]
            outsiders = [c for c in raw if c not in seeds]
            first = {c:next(j for j,s in enumerate(seeds) if c in x["near"][s]) for c in outsiders}
            n = stats["A5"][i]["targets"]-len(seeds)
            for key, selected in (("raw4",sorted(outsiders,key=raw.get,reverse=True)[:4]),
                                  ("seed_order",sorted(outsiders,key=lambda c:(first[c],-raw[c]))[:n])):
                used = [c for c in raw if c in seeds or c in selected]
                top = sorted(used,key=lambda c:2*raw[c]+r["local"][c],reverse=True)[:10]
                extra[key].append(metrics(r,top,used))
        comparisons = []
        for name, values in extra.items():
            m = breakdown("A5",name,stats["A5"],values,sources)
            m.update(ref_tokens=vector(values,"tokens").mean(),
                     ref_p95=int(np.quantile(vector(values,"tokens"),.95,method="inverted_cdf")),
                     ref_ndcg=vector(values,"ndcg10").mean())
            comparisons.append(m)
        emit(HERE/"A5-budget.csv",comparisons)
    if budget:
        emit(HERE/"matched-cost.csv",budget)
    overlaps = []
    for b,a in combinations([k for k in stats if k not in REFERENCE],2):
        for ref in ("independent","cos10"):
            target = vector(stats[ref],"ndcg10")
            l = vector(stats[a],"ndcg10")-target
            r = vector(stats[b],"ndcg10")-target
            overlaps.append(dict(method=a,other=b,reference=ref,
                both_help=int(((l>0)&(r>0)).sum()),both_hurt=int(((l<0)&(r<0)).sum()),
                only_method_helps=int(((l>0)&(r<=0)).sum()),only_other_helps=int(((r>0)&(l<=0)).sum()),
                opposite=int((l*r<0).sum())))
    if overlaps:
        emit(HERE/"overlap.csv",overlaps)
    print(len(pairs),"paired comparisons checked.", len(rows),"queries.")


if __name__ == "__main__":
    diagnostics()
