"""r005 A5. A bounded challenge to a consensus winner using score changes."""
from collections import defaultdict


def _doc(chunk):
    return chunk.rsplit("_", 1)[0]


def _gains(x):
    raw = x["raw"]
    floor = raw[x["seeds"][-1]]
    gains = defaultdict(float)
    for chunk in x["seeds"]:
        doc = _doc(chunk)
        gains[doc] = max(gains[doc], raw[chunk] - floor)
    return gains


def plan(x):
    raw, seeds = x["raw"], x["seeds"]
    gains = _gains(x)
    others = [c for c in raw if c not in seeds]
    others.sort(key=lambda c: raw[c] + gains[_doc(c)], reverse=True)
    return [*seeds, *others[:4]]


def _fixed_slots(x, local):
    """The shared H document sequence is the sole consumer of near."""
    raw = x["raw"]
    gains = _gains(x)
    first = {}
    for c in x["seeds"]:
        first.setdefault(_doc(c), x["near"][c][0] == c)
    bonus = {d: 3 * gains[d] + (0.06 if first[d] else 0.0) for d in first}
    pool = set(plan(x))
    return sorted((c for c in raw if c in pool),
                  key=lambda c: (2 * raw[c] + local[c]) + bonus[_doc(c)], reverse=True)


def _challenge(ranked, raw, local, text, *, short=True, consensus=True,
               limit=0.024, contraction=1.0):
    """Use only the query and the two score vectors of a single document.

    A smaller lead under context can be informative even if both scores
    still favour the same chunk. Restrict its influence to one swap.
    """
    if len(ranked) < 2:
        return False
    if short and (len(text.split()) >= 12 or any(ch.isdigit() for ch in text)):
        return False
    a, b = ranked[:2]
    if consensus and any(raw[c] >= raw[a] or local[c] >= local[a] for c in ranked[1:]):
        return False
    d, l = raw[a] - raw[b], local[a] - local[b]
    gap = (2 * raw[a] + local[a]) - (2 * raw[b] + local[b])
    return 0 < gap < limit and l < contraction * d


def _arrange(x, local, mode="final", **options):
    raw = x["raw"]
    template = _fixed_slots(x, local)
    if mode == "H":
        return template
    groups = defaultdict(list)
    pool = set(template)
    for c in raw:
        if c in pool:
            groups[_doc(c)].append(c)
    queues = {}
    for doc, group in groups.items():
        if mode in ("D", "L"):
            scores = raw if mode == "D" else local
            group.sort(key=scores.__getitem__, reverse=True)
        else:
            group.sort(key=lambda c: 2 * raw[c] + local[c], reverse=True)
            if _challenge(group, raw, local, x["text"], **options):
                group[0], group[1] = group[1], group[0]
        queues[doc] = iter(group)
    return [next(queues[_doc(c)]) for c in template]


def order(x, local):
    return _arrange(x, local)


def rank(x, local):
    return order(x, local)[:10]
