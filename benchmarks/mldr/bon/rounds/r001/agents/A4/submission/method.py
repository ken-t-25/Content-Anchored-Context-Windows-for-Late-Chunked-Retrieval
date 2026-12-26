"""R001 A4. Structural reranking on the paid, one-hop pool."""

# Coefficients for same-document peak, second peak, left and right support.
WEIGHTS = (1.0, 0.0, 0.0, 0.0)


def plan(x):
    return list(x["raw"])


def positions(chunk):
    doc, index = chunk.rsplit("_", 1)
    return doc, int(index)


def evidence(x, local):
    """Compute document and immediately adjacent seed support above rank 10."""
    raw, seeds = x["raw"], x["seeds"]
    base = {c: 2 * raw[c] + local[c] for c in raw}
    floor = raw[seeds[-1]]
    coords = {c: positions(c) for c in raw}
    support = {}
    left, right = {}, {}
    for seed in seeds:
        doc, index = coords[seed]
        # Units match the sum of the three cosine terms.
        margin = 3 * max(raw[seed] - floor, 0.0)
        support.setdefault(doc, [0.0, 0.0]).append(margin)
        for c in x["near"][seed]:
            other_doc, offset = coords[c]
            if other_doc != doc:
                raise ValueError("Cross-document neighbor")
            if index < offset:
                left[c] = max(left.get(c, 0.0), margin)
            elif index > offset:
                right[c] = max(right.get(c, 0.0), margin)
    peaks = {doc: sorted(v, reverse=True)[:2] for doc, v in support.items()}
    return {c: (base[c], *peaks[coords[c][0]], left.get(c, 0.0), right.get(c, 0.0))
            for c in raw}


def order(features, weights):
    peak, second, left, right = weights

    def score(c):
        own, p, s, l, r = features[c]
        return own + peak * p + second * s + left * l + right * r

    return sorted(features, key=score, reverse=True)[:10]


def rank(x, local):
    return order(evidence(x, local), WEIGHTS)
