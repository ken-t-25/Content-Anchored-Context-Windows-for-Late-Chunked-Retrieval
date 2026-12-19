"""A2. Limit the extra advantage of the leading source in budget M."""

MARGIN = 0.03
MAX_LEAD = 0.03


def _source(chunk):
    return chunk.rsplit("_", 1)[0]


def plan(x):
    raw, seeds = x["raw"], x["seeds"]
    floor = raw[seeds[9]] - MARGIN
    selected = set(seeds)
    return [c for c in raw if c in selected or raw[c] >= floor]


def _gaps(x):
    raw, seeds = x["raw"], x["seeds"]
    tenth = raw[seeds[9]]
    gaps = {}
    for c in seeds:
        doc = _source(c)
        gaps[doc] = max(gaps.get(doc, 0.0), raw[c] - tenth)
    return gaps


def rank(x, local):
    gaps = _gaps(x)
    values = sorted(gaps.values(), reverse=True)
    runner_up = values[1] if len(values) > 1 else 0.0
    # Only the leading document can exceed this bound. A uniform bonus
    # for each document leaves its within-document score order intact.
    bonus = {d: 3 * min(g, runner_up + MAX_LEAD) for d, g in gaps.items()}
    raw = x["raw"]

    def score(c):
        return 2 * raw[c] + local[c] + bonus[_source(c)]

    return sorted(plan(x), key=score, reverse=True)[:10]
