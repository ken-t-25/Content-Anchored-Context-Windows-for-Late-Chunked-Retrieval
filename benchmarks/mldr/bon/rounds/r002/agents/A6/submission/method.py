"""Fixed margin budget. Only paid chunks may participate in either stage."""


def doc(chunk):
    return chunk.rsplit("_", 1)[0]


def plan(x):
    raw, seeds = x["raw"], x["seeds"]
    threshold = raw[seeds[-1]] - 0.03
    keep = set(seeds)
    return [c for c in raw if c in keep or raw[c] >= threshold]


def scores(x, local):
    raw, seeds = x["raw"], x["seeds"]
    floor = raw[seeds[-1]]
    bonus = {}
    for c in seeds:
        d = doc(c)
        bonus[d] = max(bonus.get(d, 0.0), 3 * (raw[c] - floor))
    fused = {c: 2 * raw[c] + local[c] for c in plan(x)}
    rewarded = {c: fused[c] + bonus[doc(c)] for c in fused}
    return fused, rewarded


def top10(score):
    return sorted(score, key=score.__getitem__, reverse=True)[:10]


def promote(retained, head, k):
    """Select k leaders in corpus tie order, preserving the remaining order."""
    pool = set(retained)
    leaders = top10({c: value for c, value in head.items() if c in pool})[:k]
    seen = set(leaders)
    return leaders + [c for c in retained if c not in seen]


def rank(x, local):
    """Keep the rewarded top ten. Let a fused leader change source with support."""
    fused, rewarded = scores(x, local)
    retained = top10(rewarded)
    raw = x["raw"]
    local_ordered = {c: local[c] for c in fused}
    raw_first = promote(retained, raw, 1)
    fused_first = promote(retained, fused, 1)
    local_best = promote(retained, local_ordered, 1)[0]
    if doc(fused_first[0]) in {doc(raw_first[0]), doc(local_best)}:
        return fused_first
    return raw_first
