"""Fixed-budget cosine fusion with extra raw evidence for a separated leader."""
RAW_WEIGHT = 1.5
GAP_WEIGHT = 1.0


def plan(x):
    return list(x["raw"])


def rank(x, local):
    raw = x["raw"]
    second = raw[x["seeds"][1]]

    def score(c):
        return (RAW_WEIGHT * raw[c] + local[c]
                + GAP_WEIGHT * max(0.0, raw[c] - second))

    # Python's stable sort retains corpus order on exact ties.
    return sorted(raw, key=score, reverse=True)[:10]
