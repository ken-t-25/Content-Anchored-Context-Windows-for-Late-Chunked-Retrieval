"""r004 A1. Rank K using H's document sequence and a within-document mixture."""

# Predefined search. Each entry is a coefficient on L in D + w*L, or a
# document-level rule for that coefficient. No parameter fitting.
FIXED = {"quarter": 0.25, "equal": 1.0, "twice": 2.0}
ADAPTIVE = ("D_close", "D_clear", "L_close", "L_clear", "isolation")
PIVOT = 0.03
SELECTED = "isolation"


def document(chunk):
    return chunk.rsplit("_", 1)[0]


def _bonuses(x):
    seeds = x["seeds"]
    raw = x["raw"]
    threshold = raw[seeds[-1]]
    g, position = {}, {}
    for seed in seeds:
        doc = document(seed)
        if doc not in position:
            position[doc] = 0.06 if x["near"][seed][0] == seed else 0.0
        g[doc] = max(g.get(doc, 0.0), raw[seed] - threshold)
    return g, position


def plan(x):
    g, _ = _bonuses(x)
    seeds = x["seeds"]
    raw = x["raw"]
    extra = [c for c in raw if c not in seeds]
    extra.sort(key=lambda c: raw[c] + g[document(c)], reverse=True)
    return [*seeds, *extra[:4]]


def _profile(ids, scores):
    values = sorted((scores[c] for c in ids), reverse=True)
    if len(values) < 2:
        return 0.0, 0.0
    gap = values[0] - values[1]
    spread = values[0] - values[-1]
    return gap, gap / spread if spread else 0.0


def weight(rule, ids, raw, local):
    if rule in FIXED:
        return FIXED[rule]
    if rule == "isolation":
        # A unique peak far from the runner-up receives more mass.
        return 0.5 * (1 + _profile(ids, local)[1]) / (1 + _profile(ids, raw)[1])
    if rule not in ADAPTIVE:
        raise ValueError(rule)
    signal, regime = rule.split("_")
    gap, _ = _profile(ids, raw if signal == "D" else local)
    # Same pivot and range for both hypotheses: w in [1/4, 1], w(pivot)=1/2.
    if regime == "close":
        return 0.25 + 0.75 * PIVOT / (PIVOT + 2 * gap)
    return 0.25 + 0.75 * gap / (gap + 2 * PIVOT)


def arrange(x, local, rule):
    raw = x["raw"]
    g, position = _bonuses(x)
    allowed = set(plan(x))
    groups = {}
    for chunk in raw:
        if chunk in allowed:
            groups.setdefault(document(chunk), []).append(chunk)

    def h(chunk):
        doc = document(chunk)
        return (2 * raw[chunk] + local[chunk]) + (3 * g[doc] + position[doc])

    skeleton = sorted((c for c in raw if c in allowed), key=h, reverse=True)
    if rule == "H":
        return skeleton

    def within(ids):
        if rule in ("D", "L"):
            scores = raw if rule == "D" else local
            return sorted(ids, key=scores.__getitem__, reverse=True)
        w = weight(rule, ids, raw, local)
        return sorted(ids, key=lambda c: raw[c] + w * local[c], reverse=True)

    # Always sort from corpus order. An H position stands for one slot of
    # the same document, even after rank ten.
    streams = {doc: iter(within(ids)) for doc, ids in groups.items()}
    return [next(streams[document(c)]) for c in skeleton]


def order(x, local):
    return arrange(x, local, SELECTED)


def rank(x, local):
    return order(x, local)[:10]
