"""R005 A2. Work on the undirected edges revealed by the seed requests."""
from collections import defaultdict, deque


def doc(chunk):
    return chunk.rsplit("_", 1)[0]


def gaps(x):
    raw, seeds = x["raw"], x["seeds"]
    threshold = raw[seeds[-1]]
    margin = {}
    for c in seeds:
        d = doc(c)
        margin[d] = max(margin.get(d, 0.0), raw[c] - threshold)
    return margin


def plan(x):
    raw, seeds = x["raw"], x["seeds"]
    margin = gaps(x)
    pool = [c for c in raw if c not in seeds]
    pool.sort(key=lambda c: raw[c] + margin[doc(c)], reverse=True)
    return [*seeds, *pool[:4]]


def layout(x, local, pool):
    """Preserve the entire H document layout including slots below ten."""
    margin = gaps(x)
    bonus = {}
    for c in x["seeds"]:
        d = doc(c)
        if d not in bonus:
            bonus[d] = 3 * margin[d] + (0.06 if x["near"][c][0] == c else 0.0)
    return sorted(pool, key=lambda c: 2*x["raw"][c] + local[c] + bonus[doc(c)],
                  reverse=True)


def edges(x, pool):
    """Keep only observed K-K edges. No orientation or degree weighting."""
    adj = {c: set() for c in pool}
    for c in x["seeds"]:
        for j in x["near"][c]:
            if j != c and j in adj:
                adj[c].add(j)
                adj[j].add(c)
    return adj


def refill(h, pool, scores):
    by_doc = defaultdict(deque)
    for c in sorted(pool, key=scores.get, reverse=True):
        by_doc[doc(c)].append(c)
    return [by_doc[doc(c)].popleft() for c in h]


def transfer(i, j, raw, local):
    """Amount of j's independent advantage also observed as an uplift at i."""
    return max(0.0, min(raw[j] - raw[i], local[i] - raw[i]))


def adjustment(c, adj, raw, local, mode):
    rivals = adj[c]
    if mode == "local_gap":
        return -max((max(0.0, local[j] - local[c]) for j in rivals), default=0.0)
    if mode == "raw_gap":
        return -max((max(0.0, raw[j] - raw[c]) for j in rivals), default=0.0)
    if mode == "local_excess":
        return -max((max(0.0, local[j] - local[c] - max(0.0, raw[j] - raw[c]))
                     for j in rivals), default=0.0)
    if mode in ("corroborated", "selective"):
        # Require i to remain ahead of the apparent recipient under BOTH views.
        return max((max(0.0, min(transfer(j, c, raw, local), local[c] - local[j]))
                    for j in rivals), default=0.0)
    debit = max((transfer(c, j, raw, local) for j in rivals), default=0.0)
    credit = max((transfer(j, c, raw, local) for j in rivals), default=0.0)
    if mode == "debit":
        return -debit
    if mode == "credit":
        return credit
    if mode == "both":
        return credit - debit
    raise ValueError(mode)


def rerank(x, local, mode, strength=0.5):
    raw = x["raw"]
    requested = set(plan(x))
    pool = [c for c in raw if c in requested]
    h = layout(x, local, pool)
    if mode == "H":
        return h
    if mode in ("D", "L"):
        return refill(h, pool, raw if mode == "D" else local)
    adj = edges(x, pool)
    winner = {}
    for c in h:
        winner.setdefault(doc(c), c)
    scores = {}
    for c in pool:
        bonus = adjustment(c, adj, raw, local, mode)
        if mode == "selective":
            # A proposed winner must beat the incumbent in at least one view.
            leader = winner[doc(c)]
            advantage = max(0.0, 2*(raw[c] - raw[leader]), local[c] - local[leader])
            bonus = min(bonus, advantage)
        scores[c] = 2*raw[c] + local[c] + strength*bonus
    return refill(h, pool, scores)


def order(x, local):
    return rerank(x, local, "local_excess")


def rank(x, local):
    return order(x, local)[:10]
