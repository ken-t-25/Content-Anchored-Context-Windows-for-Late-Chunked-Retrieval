"""Fixed four-neighbor routing by predicted fusion score, then actual fusion."""
def _gaps(x):
    raw, seeds = x["raw"], x["seeds"]
    threshold = raw[seeds[-1]]
    gaps = {}
    for seed in seeds:
        source = seed.rsplit("_", 1)[0]
        gaps[source] = max(gaps.get(source, 0.0), raw[seed] - threshold)
    return {c: gaps[c.rsplit("_", 1)[0]] for c in raw}


def plan(x):
    # Setting local = raw in F + B yields 3 * (raw + gap).
    gaps = _gaps(x)
    seeds, raw = x["seeds"], x["raw"]
    extra = (c for c in raw if c not in seeds)
    return list(seeds) + sorted(extra, key=lambda c: raw[c] + gaps[c], reverse=True)[:4]


def rank(x, local):
    gaps = _gaps(x)
    raw = x["raw"]
    # Iterate in corpus order so ties are independent of request order.
    used = (c for c in raw if c in local)
    return sorted(used, key=lambda c: 2 * raw[c] + local[c] + 3 * gaps[c], reverse=True)[:10]
