"""A3: boundary priors inside H's fixed document slots. No fitted parameters."""


def doc(chunk):
    return chunk.rsplit("_", 1)[0]


def _gaps(x):
    raw, seeds = x["raw"], x["seeds"]
    threshold = raw[seeds[-1]]
    gaps = {}
    for c in seeds:
        d = doc(c)
        gaps[d] = max(gaps.get(d, 0.0), raw[c] - threshold)
    return gaps


def plan(x):
    raw, seeds = x["raw"], x["seeds"]
    gaps = _gaps(x)
    extra = [c for c in raw if c not in seeds]
    extra.sort(key=lambda c: raw[c] + gaps[doc(c)], reverse=True)
    return list(seeds) + extra[:4]


def layout(x, local):
    """Return H's full order, K grouped in corpus order, and unboosted F."""
    gaps = _gaps(x)
    bump = {}
    for seed in x["seeds"]:
        d = doc(seed)
        if d not in bump:
            is_start = x["near"][seed][0] == seed
            bump[d] = 3 * gaps[d] + (0.06 if is_start else 0.0)

    groups = {}
    scores = {}
    requested = set(plan(x))
    for c in x["raw"]:
        if c in requested:
            groups.setdefault(doc(c), []).append(c)
            scores[c] = 2 * x["raw"][c] + local[c]
    h = sorted(scores, key=lambda c: scores[c] + bump[doc(c)], reverse=True)
    return h, groups, scores


def refill(h, groups, scores):
    """Stable ties are broken in each group's original corpus order."""
    queues = {
        d: iter(sorted(chunks, key=scores.__getitem__, reverse=True))
        for d, chunks in groups.items()
    }
    return [next(queues[doc(c)]) for c in h]


def boundaries(x, state, lead, tail, adjacent):
    """Only seeds have an observed near list confirming a document boundary."""
    h, groups, scores = state
    adjusted = scores.copy()
    for chunks in groups.values():
        if len(chunks) < 2:
            continue
        first, last = chunks[0], chunks[-1]
        left = x["near"].get(first)
        right = x["near"].get(last)
        if lead and left and left[0] == first:
            rival = max(chunks[1:], key=scores.__getitem__)
            if not adjacent or rival in left[1:]:
                adjusted[first] += lead
        if tail and right and right[-1] == last:
            adjusted[last] -= tail
    return refill(h, groups, adjusted)


# (lead bonus, tail penalty, require the strongest non-lead to be adjacent)
FINAL = (0.02, 0.06, True)


def order(x, local):
    return boundaries(x, layout(x, local), *FINAL)


def rank(x, local):
    return order(x, local)[:10]
