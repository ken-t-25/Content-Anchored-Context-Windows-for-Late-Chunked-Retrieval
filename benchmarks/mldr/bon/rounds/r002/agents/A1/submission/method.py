"""r002 A1. Fixed margin pool M and seed document bonus B."""


def document(chunk):
    return chunk.rsplit("_", 1)[0]


def plan(x):
    seeds, raw = x["seeds"], x["raw"]
    cutoff = raw[seeds[9]] - 0.03
    keep = set(seeds)
    return [c for c in raw if c in keep or raw[c] >= cutoff]


def order(x, local, bonus):
    """Rank a requested pool. Stable sort retains corpus order for ties."""
    raw, seeds = x["raw"], x["seeds"]
    scores = {c: 2 * raw[c] + local[c] for c in raw if c in local}
    if bonus:
        t = raw[seeds[9]]
        rewards = {}
        for c in seeds:
            d = document(c)
            rewards[d] = max(rewards.get(d, 0.0), 3 * (raw[c] - t))
        for c in scores:
            scores[c] += rewards[document(c)]
    return sorted(scores, key=scores.get, reverse=True)


def rank(x, local):
    if local.keys() != set(plan(x)):
        raise ValueError("Local scores must match the requested margin pool")
    return order(x, local, bonus=True)[:10]
