"""Fixed r003 retrieval requests and source rewards. No files, labels or model calls."""


def doc(chunk):
    return chunk.rsplit("_", 1)[0]


def support(x):
    raw, seeds = x["raw"], x["seeds"]
    t = raw[seeds[-1]]
    g = {}
    for chunk in seeds:
        d = doc(chunk)
        g[d] = max(g.get(d, 0.0), raw[chunk] - t)
    return g


def plan(x):
    seeds, raw = x["seeds"], x["raw"]
    g = support(x)
    extra = {c for s in seeds for c in x["near"][s]} - set(seeds)
    # Iterate in corpus order, including when two seed neighborhoods overlap.
    ordered = sorted((c for c in raw if c in extra),
                     key=lambda c: raw[c] + g[doc(c)], reverse=True)
    return list(seeds) + ordered[:4]


def rerank(x, local, bonus):
    raw = x["raw"]
    requested = set(plan(x))
    return sorted((c for c in raw if c in requested),
                  key=lambda c: 2 * raw[c] + local[c] + bonus[doc(c)], reverse=True)[:10]



def rewards(x, local):
    """Reward the leading document only for the margin over its closest rival."""
    g = support(x)
    levels = sorted(g.values(), reverse=True)
    rival = levels[1] if len(levels) > 1 else levels[0]
    return {d: 3 * max(v - rival, 0.0) for d, v in g.items()}


def rank(x, local):
    return rerank(x, local, rewards(x, local))
