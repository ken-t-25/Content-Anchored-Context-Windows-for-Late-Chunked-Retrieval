"""r004 A2. Derive K before local scoring, then fix the complete H document sequence."""

from collections import defaultdict


def doc(c):
    return c.rsplit("_", 1)[0]


def priors(x):
    seeds, raw = x["seeds"], x["raw"]
    bottom = raw[seeds[-1]]
    gain, lead = {}, {}
    for c in seeds:
        d = doc(c)
        gain[d] = max(gain.get(d, 0.0), raw[c] - bottom)
        lead.setdefault(d, 0.06 if x["near"][c][0] == c else 0.0)
    return gain, lead


def plan(x):
    gain, _ = priors(x)
    seeds, raw = x["seeds"], x["raw"]
    extra = [c for c in raw if c not in seeds]
    extra.sort(key=lambda c: raw[c] + gain[doc(c)], reverse=True)
    return list(seeds) + extra[:4]


def layout(x, local):
    gain, lead = priors(x)
    raw = x["raw"]
    # raw iteration supplies corpus order for both global and within-document ties.
    fusion = {c: 2 * raw[c] + local[c] for c in raw if c in local}
    h = sorted(fusion, key=lambda c: fusion[c] + (3 * gain[doc(c)] + lead[doc(c)]),
               reverse=True)
    return h, fusion


def refill(h, scores):
    by_doc = defaultdict(list)
    for c in sorted(scores, key=scores.get, reverse=True):
        by_doc[doc(c)].append(c)
    it = {d: iter(group) for d, group in by_doc.items()}
    return [next(it[doc(c)]) for c in h]


def edges(x, local, mode="visible"):
    """Undirected links. Include raw-only neighbors when their D is visible."""
    graph = {c: [] for c in local}
    for seed, near in x["near"].items():
        for c in near:
            if c == seed:
                continue
            if c not in graph[seed]:
                graph[seed].append(c)
            if c in graph and seed not in graph[c]:
                graph[c].append(seed)
    if mode == "complete":
        # An extra pair may be consecutive even if neither member is a seed.
        positions = {(doc(c), int(c.rsplit("_", 1)[1])): c for c in x["raw"]}
        for c, ns in graph.items():
            i = int(c.rsplit("_", 1)[1])
            for side in (i - 1, i + 1):
                j = positions.get((doc(c), side))
                if j is not None and j not in ns:
                    ns.append(j)
    return graph


def adjusted(x, local, fusion, graph, raw_weight, change_weight):
    raw = x["raw"]
    scores = {}
    for c, base in fusion.items():
        ns = graph[c]
        # Divide by the center-inclusive window size. No extrapolation of missing L.
        gap = sum(raw[c] - raw[n] for n in ns)
        change = sum(local[n] - raw[n] for n in ns if n in local)
        scores[c] = base + (raw_weight * gap + change_weight * change) / (len(ns) + 1)
    return scores


def contrast(x, local, h, fusion, raw_weight, change_weight):
    graph = edges(x, local)
    return refill(h, adjusted(x, local, fusion, graph, raw_weight, change_weight))


def adjacent(x, local, mode="visible"):
    """One pass of disjoint within-document swaps, from the best H slot down."""
    if set(local) != set(plan(x)):
        raise ValueError("A2 requires exactly the planned K local scores")
    h, fusion = layout(x, local)
    graph = edges(x, local, mode)
    scores = adjusted(x, local, fusion, graph, 0, -1)
    corpus = {c: i for i, c in enumerate(fusion)}
    slots = defaultdict(list)
    for i, c in enumerate(h):
        slots[doc(c)].append(i)
    for group in slots.values():
        j = 0
        while j + 1 < len(group):
            a, b = group[j], group[j + 1]
            u, v = h[a], h[b]
            if (v in graph[u] and local[v] > x["raw"][v]
                    and (-scores[v], corpus[v]) < (-scores[u], corpus[u])):
                h[a], h[b] = v, u
                j += 2
            else:
                j += 1
    return h


def order(x, local):
    return adjacent(x, local)


def rank(x, local):
    return order(x, local)[:10]

