"""r005 A6. Request context only on the fixed small-gap branch."""

# Fixed policy, with no corpus-specific state.
GAP = 0.025
MARGIN = 0.03
EXTRAS = 4
FIRST_DOC = 0.06
FIRST_CHUNK = 0.02
LAST_PENALTY = 0.06


def _doc(c):
    return c.rsplit("_", 1)[0]


def _open(x):
    a, b = x["seeds"][:2]
    return x["raw"][a] - x["raw"][b] <= GAP


def _gains(x):
    # Keep the seed ordering for t and H even on a tiny raw-score inversion.
    raw, seeds = x["raw"], x["seeds"]
    t = raw[seeds[9]]
    gains = {}
    for c in seeds:
        d = _doc(c)
        gains[d] = max(gains.get(d, 0.0), raw[c] - t)
    return gains


def plan(x):
    if not _open(x):
        return []
    raw, seeds = x["raw"], x["seeds"]
    gains = _gains(x)
    neighbors = [c for c in raw if c not in seeds]
    neighbors.sort(key=lambda c: raw[c] + gains[_doc(c)], reverse=True)
    return [*seeds, *neighbors[:EXTRAS]]


def _closed(x, gains):
    raw, seeds = x["raw"], x["seeds"]
    cutoff = raw[seeds[9]] - MARGIN
    pool = [c for c in raw if c in seeds or raw[c] >= cutoff]
    return sorted(pool, key=lambda c: 3 * raw[c] + 3 * gains[_doc(c)], reverse=True)[:10]


def _adjusted(candidates, near, f):
    """Compute both boundary changes from unmodified F, on seed evidence only."""
    scores = {}
    for c in candidates:
        score = f[c]
        if c in near:
            neighbors = near[c]
            if len(candidates) > 1 and neighbors[0] == c and len(neighbors) > 1:
                best_other = max((k for k in candidates if k != c), key=f.get)
                if best_other == neighbors[1]:
                    score += FIRST_CHUNK
            if neighbors[-1] == c:
                score -= LAST_PENALTY
        scores[c] = score
    return sorted(candidates, key=scores.get, reverse=True)


def rank(x, local):
    gains = _gains(x)
    if not _open(x):
        return _closed(x, gains)

    near, raw = x["near"], x["raw"]
    requested = set(plan(x))
    # Corpus order is the stable tie breaker throughout H and P.
    pool = [c for c in raw if c in requested]
    f = {c: 2 * raw[c] + local[c] for c in pool}
    bonus = {}
    for s in x["seeds"]:
        bonus.setdefault(_doc(s), FIRST_DOC if near[s][0] == s else 0.0)
    groups = {}
    for c in pool:
        groups.setdefault(_doc(c), []).append(c)
    h = sorted(pool, key=lambda c: f[c] + (3 * gains[_doc(c)] + bonus[_doc(c)]),
               reverse=True)
    by_document = {d: iter(_adjusted(group, near, f)) for d, group in groups.items()}
    return [next(by_document[_doc(c)]) for c in h][:10]
