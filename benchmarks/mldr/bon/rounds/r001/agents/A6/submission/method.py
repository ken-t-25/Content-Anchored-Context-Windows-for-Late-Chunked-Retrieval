"""A6. A logarithmic prior on measured contextual input length."""
from math import log2

SLOPE = 0.010


def plan(x):
    """Match the Cos3 requests, in corpus order."""
    region = set(x["seeds"])
    for seed in x["seeds"][:3]:
        region.update(x["near"][seed])
    return [c for c in x["raw"] if c in region]


def rank(x, local):
    """The prior adds SLOPE to the mean cosine per doubling of input size."""
    def score(c):
        mean = (2 * x["raw"][c] + local[c]) / 3
        return mean + SLOPE * log2(x["tokens"][c] / 512)

    return sorted(plan(x), key=score, reverse=True)[:10]
