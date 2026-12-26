"""A5, r003. Pure inference from the one-step pool and paid local scores."""


def doc(c):
    return c.rsplit("_", 1)[0]


def leaders(x):
    top = {}
    for c in x["seeds"]:
        top.setdefault(doc(c), c)
    return top


def gains(x):
    raw = x["raw"]
    floor = raw[x["seeds"][-1]]
    g = {}
    for c in x["seeds"]:
        d = doc(c)
        g[d] = max(g.get(d, 0.0), raw[c] - floor)
    return g


def plan(x):
    raw, seeds = x["raw"], x["seeds"]
    g = gains(x)
    others = [c for c in raw if c not in seeds]
    others.sort(key=lambda c: raw[c] + g[doc(c)], reverse=True)
    return list(seeds) + others[:4]


def ordered(x, local, bonus):
    raw = x["raw"]
    return sorted((c for c in raw if c in local),
                  key=lambda c: 2 * raw[c] + local[c] + bonus[doc(c)], reverse=True)[:10]


HEAD_BONUS = 0.06


def rewards(x, local):
    # The first ranked seed defines position, independently of the numerical max for g.
    top = leaders(x)
    return {d: 3 * g + HEAD_BONUS * (x["near"][top[d]][0] == top[d])
            for d, g in gains(x).items()}


def rank(x, local):
    if set(local) != set(plan(x)):
        raise ValueError("Expected local scores for exactly the planned chunks")
    return ordered(x, local, rewards(x, local))
