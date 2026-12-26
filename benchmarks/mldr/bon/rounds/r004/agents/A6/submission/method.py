"""r004 A6. Fixed gap switch with a document-start bonus only on the open path."""

GAP = 0.025
NEIGHBORS = 4
BONUS = 0.06
MARGIN = 0.03


def document(chunk):
    return chunk.rsplit("_", 1)[0]


def is_open(x):
    first, second = x["seeds"][:2]
    return x["raw"][first] - x["raw"][second] <= GAP


def _features(x):
    raw, seeds = x["raw"], x["seeds"]
    first, maximum = {}, {}
    for seed in seeds:
        doc = document(seed)
        first.setdefault(doc, seed)
        maximum[doc] = max(maximum.get(doc, raw[seed]), raw[seed])
    floor = raw[seeds[9]]
    gains = {doc: max(0.0, score - floor) for doc, score in maximum.items()}
    return first, gains


def plan(x):
    if not is_open(x):
        return []
    raw, seeds = x["raw"], x["seeds"]
    _, gains = _features(x)
    extra = sorted((c for c in raw if c not in seeds),
                   key=lambda c: raw[c] + gains[document(c)], reverse=True)
    return list(seeds) + extra[:NEIGHBORS]


def rank(x, local):
    raw, seeds = x["raw"], x["seeds"]
    first, gains = _features(x)
    # Iterate in corpus order before the stable sort, including when K is seed-first.
    if not is_open(x):
        cutoff = raw[seeds[9]] - MARGIN
        pool = (c for c in raw if c in seeds or raw[c] >= cutoff)
        return sorted(pool, key=lambda c: 3 * raw[c] + 3 * gains[document(c)],
                      reverse=True)[:10]

    requested = set(plan(x))
    boost = {d: 3 * gains[d] + (BONUS if x["near"][s][0] == s else 0.0)
             for d, s in first.items()}
    return sorted((c for c in raw if c in requested),
                  key=lambda c: (2 * raw[c] + local[c]) + boost[document(c)],
                  reverse=True)[:10]
