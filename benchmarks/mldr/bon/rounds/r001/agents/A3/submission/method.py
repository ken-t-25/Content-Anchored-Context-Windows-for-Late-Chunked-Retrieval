"""Request all Cos3 contexts or none, using only independent scores."""


def enabled(x):
    raw = x["raw"]
    seeds = x["seeds"]
    best = raw[seeds[0]]
    return best - raw[seeds[1]] < .02 or best - raw[seeds[9]] < .04


def plan(x):
    if not enabled(x):
        return []
    seeds = x["seeds"]
    region = set(seeds)
    for c in seeds[:3]:
        region.update(x["near"][c])
    return [c for c in x["raw"] if c in region]


def rank(x, local):
    requested = plan(x)
    if set(requested) != set(local):
        raise ValueError("Expected exactly the requested Cos3 scores")
    if not requested:
        return list(x["seeds"])
    raw = x["raw"]
    return sorted(requested, key=lambda c: 2 * raw[c] + local[c], reverse=True)[:10]
