"""r002 A5. Request context for close leaders, retain document evidence on both paths."""

GAP = 0.025
MARGIN = 0.03


def _doc(chunk):
    return chunk.rsplit("_", 1)[0]


def _pool(x):
    seeds, raw = x["seeds"], x["raw"]
    cutoff = raw[seeds[-1]] - MARGIN
    return [k for k, score in raw.items() if k in seeds or score >= cutoff]


def plan(x):
    first, second = x["seeds"][:2]
    if x["raw"][first] - x["raw"][second] > GAP:
        return []
    return _pool(x)


def rank(x, local):
    raw, seeds = x["raw"], x["seeds"]
    requested = plan(x)
    if set(local) != set(requested):
        raise ValueError("Local scores must exactly match the planned requests")
    threshold = raw[seeds[-1]]
    best = {}
    for key in seeds:
        d = _doc(key)
        best[d] = max(best.get(d, threshold), raw[key])

    def score(key):
        bonus = 3 * max(0., best[_doc(key)] - threshold)
        base = 2 * raw[key] + local[key] if requested else 3 * raw[key]
        return base + bonus

    return sorted(requested or _pool(x), key=score, reverse=True)[:10]
