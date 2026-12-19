"""r003 A2. Compare raw and requested local evidence within the same source."""

RULE = "half_gate"


def doc(chunk):
    return chunk.rsplit("_", 1)[0]


def maxima(scores):
    best = {}
    for c, value in scores.items():
        d = doc(c)
        best[d] = max(value, best.get(d, value))
    return best


def gains(x):
    raw, seeds = x["raw"], x["seeds"]
    floor = raw[seeds[-1]]
    return {d: max(0., v - floor) for d, v in maxima({c: raw[c] for c in seeds}).items()}


def plan(x):
    raw, seeds = x["raw"], x["seeds"]
    g = gains(x)
    extras = [c for c in raw if c not in seeds]
    extras.sort(key=lambda c: raw[c] + g[doc(c)], reverse=True)
    return list(seeds) + extras[:4]


def conflict(x, local):
    raw = x["raw"]
    ids = [c for c in raw if c in local]
    a, b = max(ids, key=raw.get), max(ids, key=local.get)
    if doc(a) != doc(b):
        return "across"
    return "same" if a == b else "within"


def bonus(x, local, rule):
    g = gains(x)
    if rule in ("zero", "half", "full"):
        factor = {"zero": 0., "half": 1.5, "full": 3.}[rule]
    elif rule in ("exact_gate", "doc_gate", "half_gate"):
        state = conflict(x, local)
        factor = 3.
        if state == "across":
            factor = 1.5 if rule == "half_gate" else 0.
        elif state == "within" and rule == "exact_gate":
            factor = 0.
    else:
        seeds, raw = x["seeds"], x["raw"]
        floor = min(local[c] for c in seeds)
        if rule == "shared":
            # A common witness must provide both scores in each document.
            best = maxima({c: 2 * raw[c] + local[c] for c in local})
            base = 2 * raw[seeds[-1]] + floor
            return {d: best[d] - base for d in g}
        if rule == "cross_blend" and conflict(x, local) != "across":
            return {d: 3 * v for d, v in g.items()}
        support = maxima({c: local[c] for c in seeds} if rule == "blend_seed" else local)
        h = {d: support[d] - floor for d in g}
        if rule == "min_support":
            return {d: 3 * min(g[d], h[d]) for d in g}
        if rule in ("blend", "blend_seed", "cross_blend"):
            return {d: 2 * g[d] + h[d] for d in g}
        raise ValueError(rule)
    return {d: factor * v for d, v in g.items()}


def rewards(x, local):
    return bonus(x, local, RULE)


def ranked(x, local, add):
    raw = x["raw"]
    ids = [c for c in raw if c in local]
    return sorted(ids, key=lambda c: 2 * raw[c] + local[c] + add[doc(c)],
                  reverse=True)[:10]


def rank(x, local):
    return ranked(x, local, rewards(x, local))
