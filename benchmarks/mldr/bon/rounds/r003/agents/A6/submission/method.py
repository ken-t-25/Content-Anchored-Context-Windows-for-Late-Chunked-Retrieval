"""r003 A6. Only the two fixed routes given in ROUND.md."""

GAP = 0.025
MARGIN = 0.03
EXTRA = 4
BONUS = 3


def doc(chunk):
    return chunk.rsplit("_", 1)[0]


def gains(x):
    seeds, raw = x["seeds"], x["raw"]
    t = raw[seeds[-1]]
    g = {}
    for c in seeds:
        d = doc(c)
        g[d] = max(g.get(d, 0.0), raw[c] - t)
    return g


def plan(x):
    seeds, raw = x["seeds"], x["raw"]
    if raw[seeds[0]] - raw[seeds[1]] > GAP:
        return []
    g = gains(x)
    neighbors = [c for c in raw if c not in seeds]
    neighbors.sort(key=lambda c: raw[c] + g[doc(c)], reverse=True)
    return seeds + neighbors[:EXTRA]


def rank(x, local):
    raw, seeds = x["raw"], x["seeds"]
    if local.keys() != set(plan(x)):
        raise ValueError("Local scores must exactly match the requested targets")
    g = gains(x)
    if local:
        base = {c: 2 * raw[c] + local[c] for c in raw if c in local}
    else:
        floor = raw[seeds[-1]] - MARGIN
        base = {c: 3 * v for c, v in raw.items() if c in seeds or v >= floor}
    return sorted(base, key=lambda c: base[c] + BONUS * g[doc(c)], reverse=True)[:10]
