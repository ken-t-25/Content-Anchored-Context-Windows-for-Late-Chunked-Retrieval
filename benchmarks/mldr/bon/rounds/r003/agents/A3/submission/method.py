"""r003 A3. Count disjoint runs of seed chunks per document."""


def document(chunk):
    return chunk.rsplit("_", 1)[0]


def gaps(x):
    raw, seeds = x["raw"], x["seeds"]
    floor = raw[seeds[-1]]
    out = {}
    for c in seeds:
        d = document(c)
        out[d] = max(out.get(d, 0.0), raw[c] - floor)
    return out


def plan(x):
    seeds, raw = x["seeds"], x["raw"]
    gap = gaps(x)
    pool = {c for s in seeds for c in x["near"][s]} - set(seeds)
    extra = sorted((c for c in raw if c in pool),
                   key=lambda c: raw[c] + gap[document(c)], reverse=True)
    return list(seeds) + extra[:4]


def rewards(x, local):
    gap = gaps(x)
    peak = 3 * max(gap.values())
    runs = dict.fromkeys(gap, 0)
    seen = set()
    # Seed adjacency forms paths. Count each vertex and subtract each edge once.
    for c in x["seeds"]:
        runs[document(c)] += 1 - len(seen.intersection(x["near"][c]))
        seen.add(c)
    return {d: 3*g/2 + peak*(1 - 1/runs[d])/4 for d, g in gap.items()}


def rank(x, local):
    bonus = rewards(x, local)
    raw = x["raw"]
    return sorted((c for c in raw if c in local),
                  key=lambda c: 2*raw[c] + local[c] + bonus[document(c)],
                  reverse=True)[:10]
