"""r005 A3. Fixed requests, H document slots, and a protected P ordering."""


HEAD_BONUS = 0.02
END_PENALTY = 0.06


def _doc(chunk):
    return chunk.rsplit("_", 1)[0]


def _gains(x):
    raw, seeds = x["raw"], x["seeds"]
    cut = raw[seeds[9]]
    gains = {}
    for c in seeds:
        doc = _doc(c)
        gains[doc] = max(gains.get(doc, 0.0), raw[c] - cut)
    return gains


def plan(x):
    raw, seeds = x["raw"], x["seeds"]
    g = _gains(x)
    allowed = {c for seed in seeds for c in x["near"][seed]}
    extra = [c for c in raw if c not in seeds and c in allowed]
    extra.sort(key=lambda c: raw[c] + g[_doc(c)], reverse=True)
    return list(seeds) + extra[:4]


def _layout(x, local):
    raw, near = x["raw"], x["near"]
    pool = set(plan(x))
    g = _gains(x)
    bonus = {}
    for c in x["seeds"]:
        bonus.setdefault(_doc(c), 0.06 if near[c][0] == c else 0.0)
    f = {c: 2 * raw[c] + local[c] for c in raw if c in pool}
    h = sorted(f, key=lambda c: f[c] + (3 * g[_doc(c)] + bonus[_doc(c)]), reverse=True)
    groups = {}
    for c in f:  # Corpus order gives deterministic ties for every within-document sort.
        groups.setdefault(_doc(c), []).append(c)
    return f, h, groups


def _prior(group, near, f):
    adjusted = {c: f[c] for c in group}
    for c in group:
        if c not in near:
            continue
        ns = near[c]
        if ns[0] == c and len(ns) > 1 and len(group) > 1:
            other = max((d for d in group if d != c), key=f.get)
            if other == ns[1]:
                adjusted[c] += HEAD_BONUS
        if ns[-1] == c:
            adjusted[c] -= END_PENALTY
    return adjusted


def _refill(h, groups):
    by_doc = {d: iter(group) for d, group in groups.items()}
    return [next(by_doc[_doc(c)]) for c in h]


def _proposals(x, local):
    f, h, groups = _layout(x, local)
    for doc, group in groups.items():
        score = _prior(group, x["near"], f)
        groups[doc] = sorted(group, key=score.get, reverse=True)
    return h, groups


def _protect(a, b, x, local):
    """Veto a large raw-score sacrifice caused by a contested end penalty."""
    near = x["near"]
    return (
        a in near and near[a][-1] == a
        and 2 * (x["raw"][a] - x["raw"][b]) > END_PENALTY / 2
        and local[a] < local[b]
    )


def order(x, local):
    h, groups = _proposals(x, local)
    a = h[0]
    group = groups[_doc(a)]
    if _protect(a, group[0], x, local):
        group.remove(a)
        group.insert(0, a)
    return _refill(h, groups)


def rank(x, local):
    return order(x, local)[:10]
