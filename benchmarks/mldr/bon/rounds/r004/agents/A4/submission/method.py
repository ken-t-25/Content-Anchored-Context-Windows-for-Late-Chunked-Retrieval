"""r004 A4. A conditional logit fills the fixed H document slots."""
import json
import math
from functools import lru_cache
from pathlib import Path


def doc(chunk):
    return chunk.rsplit("_", 1)[0]


def _anchors(x):
    raw = x["raw"]
    threshold = raw[x["seeds"][-1]]
    gain, lead = {}, {}
    for c in x["seeds"]:
        d = doc(c)
        gain[d] = max(gain.get(d, 0.0), raw[c] - threshold)
        lead.setdefault(d, 0.06 if x["near"][c][0] == c else 0.0)
    return gain, lead


def plan(x):
    gain, _ = _anchors(x)
    seeds, raw = x["seeds"], x["raw"]
    extras = [c for c in raw if c not in seeds]
    extras.sort(key=lambda c: raw[c] + gain[doc(c)], reverse=True)
    return list(seeds) + extras[:4]


def slots(x, local):
    """Use raw order for every stable tie, also when K is in request order."""
    raw = x["raw"]
    gain, lead = _anchors(x)
    pool = [c for c in raw if c in local]

    def h(c):
        d = doc(c)
        return (2 * raw[c] + local[c]) + (3 * gain[d] + lead[d])

    return sorted(pool, key=h, reverse=True)


def refill(x, template, scores):
    queues = {}
    for c in x["raw"]:
        if c in scores:
            queues.setdefault(doc(c), []).append(c)
    streams = {d: iter(sorted(chunks, key=scores.get, reverse=True))
               for d, chunks in queues.items()}
    return [next(streams[doc(c)]) for c in template]


FEATURES = ("D", "L", "adjacent_D_excess", "log_window_tokens",
            "seed", "first_seed", "last_seed")


def features(x, local):
    """All visible seed-neighbor edges, including D-only neighbors outside K."""
    raw = x["raw"]
    pressure = dict.fromkeys(local, 0.0)
    for s in x["seeds"]:
        for c in x["near"][s]:
            pressure[s] = max(pressure[s], raw[c] - raw[s])
            if c in pressure:
                pressure[c] = max(pressure[c], raw[s] - raw[c])
    result = {}
    for c in local:
        near = x["near"].get(c)
        result[c] = (raw[c], local[c], pressure[c], math.log(x["tokens"][c]),
                     int(near is not None), int(bool(near) and near[0] == c),
                     int(bool(near) and near[-1] == c))
    return result


def learned_order(x, local, weights):
    # The training document mean subtracts the same constant from all its logits.
    scores = {c: math.fsum(w * v for w, v in zip(weights, row, strict=True))
              for c, row in features(x, local).items()}
    return refill(x, slots(x, local), scores)


@lru_cache(maxsize=1)
def _frozen_weights():
    model = json.loads(Path(__file__).with_name("weights.bin").read_bytes())
    if tuple(model["features"]) != FEATURES:
        raise ValueError("Unexpected weight layout")
    return tuple(model["weights"])


def order(x, local):
    return learned_order(x, local, _frozen_weights())


def rank(x, local):
    return order(x, local)[:10]
