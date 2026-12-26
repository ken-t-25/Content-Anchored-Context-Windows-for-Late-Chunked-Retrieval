"""r002 A3. Preserve the union of the plain and rewarded top-ten sources."""

MARGIN = 0.03
REWARD = 3
LIMIT = 10


def _doc(chunk):
    return chunk.rsplit("_", 1)[0]


def plan(x):
    raw, seeds = x["raw"], x["seeds"]
    floor = raw[seeds[-1]] - MARGIN
    return [c for c in raw if c in seeds or raw[c] >= floor]


def _orders(x, local):
    raw = x["raw"]
    seeds = x["seeds"]
    tenth = raw[seeds[-1]]
    best = {}
    for c in seeds:
        d = _doc(c)
        best[d] = max(raw[c], best.get(d, tenth))

    # Both sorts start in corpus order, irrespective of local dict order.
    base = {c: 2 * raw[c] + local[c] for c in plan(x)}
    rewarded = {c: f + REWARD * (best[_doc(c)] - tenth) for c, f in base.items()}
    return (sorted(base, key=base.get, reverse=True),
            sorted(rewarded, key=rewarded.get, reverse=True))


def _reserve(plain, rewarded, depth):
    # Each source in the one-hop pool descends from one of ten seeds.
    # Protect its highest-ranked chunk once. Within a source B is constant.
    protected = {_doc(c) for c in plain[:depth] + rewarded[:LIMIT]}
    leaders = set()
    for c in rewarded:
        d = _doc(c)
        if d in protected:
            leaders.add(c)
            protected.remove(d)
    if protected or len(leaders) > LIMIT or len(rewarded) < LIMIT:
        raise ValueError("Infeasible source reservation")
    # Fill the remaining slots in order without moving the leaders to the head.
    extra = LIMIT - len(leaders)
    output = []
    for c in rewarded:
        if c in leaders:
            output.append(c)
        elif extra:
            output.append(c)
            extra -= 1
    return output


def rank(x, local):
    plain, rewarded = _orders(x, local)
    return _reserve(plain, rewarded, LIMIT)
