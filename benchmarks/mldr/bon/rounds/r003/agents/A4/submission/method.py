"""r003 A4. Frozen conditional logit, with one score adjustment per document."""
from functools import lru_cache
from math import exp, fsum, isfinite, log
from pathlib import Path
from struct import Struct


SCALE = 0.03
UNIT = 3 * SCALE
PARAMS = Struct("<8d")


def doc(chunk):
    return chunk.rsplit("_", 1)[0]


def peaks(x):
    raw = x["raw"]
    high = {}
    for c in x["seeds"]:
        d = doc(c)
        high[d] = max(raw[c], high.get(d, raw[c]))
    return high


def plan(x):
    seeds = x["seeds"]
    raw = x["raw"]
    t = raw[seeds[-1]]
    g = {d: max(0., v - t) for d, v in peaks(x).items()}
    # raw is the legal one-step pool in corpus order.
    others = [c for c in raw if c not in seeds]
    others.sort(key=lambda c: raw[c] + g[doc(c)], reverse=True)
    return list(seeds) + others[:4]


def features(x, local):
    """Return F, best F per source and seven label-free source covariates."""
    raw, seeds = x["raw"], x["seeds"]
    t = raw[seeds[-1]]
    high = peaks(x)
    groups = {d: [] for d in high}
    f = {}
    for c in local:
        groups[doc(c)].append(c)
        f[c] = 2 * raw[c] + local[c]
    top, z = {}, {}
    for d, chunks in groups.items():
        top[d] = max(f[c] for c in chunks)
        peak_l = max(local[c] for c in chunks)
        second = max((v for s, v in high.items() if s != d), default=high[d])
        z[d] = (
            (top[d] - 3 * t) / UNIT,
            max(0., high[d] - t) / SCALE,
            (peak_l - t) / SCALE,
            log(sum(c in seeds for c in chunks)),
            log(fsum(exp((f[c] - top[d]) / UNIT) for c in chunks)),
            log(fsum(exp((local[c] - peak_l) / SCALE) for c in chunks)),
            max(0., high[d] - second) / SCALE,
        )
    return f, top, z


def offsets(top, z, w):
    """Subtract the F peak so F+reward equals the fitted logit up to positive scale."""
    if w[0] <= 0 or not all(map(isfinite, w)):
        raise ValueError("Invalid conditional logit weights")
    return {d: UNIT / w[0] * fsum(a * b for a, b in zip(w[1:], v, strict=True)) - top[d]
            for d, v in z.items()}


@lru_cache(maxsize=1)
def weights():
    return PARAMS.unpack(Path(__file__).with_name("weights.bin").read_bytes())


def rewards(x, local):
    _, top, z = features(x, local)
    return offsets(top, z, weights())


def order(raw, f, bonus):
    return sorted((c for c in raw if c in f),
                  key=lambda c: f[c] + bonus[doc(c)], reverse=True)[:10]


def rank(x, local):
    f, top, z = features(x, local)
    return order(x["raw"], f, offsets(top, z, weights()))
