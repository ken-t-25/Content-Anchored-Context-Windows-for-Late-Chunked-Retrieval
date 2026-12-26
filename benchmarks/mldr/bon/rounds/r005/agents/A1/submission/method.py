"""r005 A1. Frozen two-score conditional logit within the document slots of H."""
from functools import lru_cache
import json
import math
from pathlib import Path


def doc(chunk):
    return chunk.rsplit("_", 1)[0]


def _gaps(x):
    seeds, raw = x["seeds"], x["raw"]
    threshold = raw[seeds[-1]]
    gaps = {}
    for c in seeds:
        d = doc(c)
        gaps[d] = max(gaps.get(d, 0.0), raw[c] - threshold)
    return gaps


def plan(x):
    seeds, raw = x["seeds"], x["raw"]
    gaps = _gaps(x)
    # The supplied raw keys are already the legal one-step pool, in corpus order.
    extra = [c for c in raw if c not in seeds]
    extra.sort(key=lambda c: raw[c] + gaps[doc(c)], reverse=True)
    return [*seeds, *extra[:4]]


def h_order(x, local):
    """All requested chunks, retaining corpus order for ties even across documents."""
    raw, gaps = x["raw"], _gaps(x)
    lead = {}
    for seed in x["seeds"]:
        lead.setdefault(doc(seed), 0.06 if x["near"][seed][0] == seed else 0.0)
    bonus = {d: 3 * g + lead[d] for d, g in gaps.items()}
    pool = (c for c in raw if c in local)
    return sorted(pool, key=lambda c: (2 * raw[c] + local[c]) + bonus[doc(c)], reverse=True)


def refill(x, local, h, weights):
    """Only D and L enter the score. Document identity serves only to refill slots."""
    wd, wl = weights
    groups = {}
    for c, raw in x["raw"].items():
        if c in local:
            groups.setdefault(doc(c), []).append(c)
    for group in groups.values():
        group.sort(key=lambda c: wd * x["raw"][c] + wl * local[c], reverse=True)
    streams = {d: iter(group) for d, group in groups.items()}
    return [next(streams[doc(c)]) for c in h]


@lru_cache(maxsize=1)
def _weights():
    data = Path(__file__).with_name("weights.bin").read_text(encoding="utf-8")
    wd, wl = json.loads(data)["weights"]
    if not (math.isfinite(wd) and math.isfinite(wl)):
        raise ValueError("Invalid frozen coefficients")
    return wd, wl


def order(x, local):
    if set(plan(x)) != set(local):
        raise ValueError("Expected exactly the K local scores")
    return refill(x, local, h_order(x, local), _weights())


def rank(x, local):
    return order(x, local)[:10]
