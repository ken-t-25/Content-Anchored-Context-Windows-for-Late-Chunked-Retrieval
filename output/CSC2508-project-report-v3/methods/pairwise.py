"""A4. Bounded pairwise textual preferences within each document."""

import re
import unicodedata
from itertools import combinations, pairwise

_STOP = frozenset("""
a an the and or in on at to from of for with by as that this these those
which what who whom whose where when why how is are was were be been being
do does did can could would should will have has had it its their they
he she his her s
""".split())
_CAP = 0.05
_PRIOR = 2


def plan(x):
    return []


def _features(text):
    words = [w for w in re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())
             if w not in _STOP]
    terms = {(w,) for w in words}
    # A second vote for a literal number. Repetition does not add votes.
    terms.update((None, w) for w in words if w.isdecimal())
    terms.update((a, b) for a, b in pairwise(words) if a != b)
    return terms


def _margin(a, b):
    left, right = len(a - b), len(b - a)
    return _CAP * (left - right) / (_PRIOR + left + right)


def _ranked_pairs(n, edges):
    """Lock preferences strongest first, maintaining transitive closure."""
    after = [set() for _ in range(n)]
    # Stable sort breaks equal strengths by original pair enumeration.
    for _, winner, loser in sorted(edges, key=lambda e: -e[0]):
        if winner in after[loser]:
            continue
        tail = {loser} | after[loser]
        for k in range(n):
            if k == winner or winner in after[k]:
                after[k].update(tail)
    return sorted(range(n), key=lambda i: -len(after[i]))


def _order(evidence, raw):
    edges = []
    for i, j in combinations(range(len(raw)), 2):
        lexical = _margin(evidence[i], evidence[j])
        margin = raw[i] - raw[j] + lexical
        if lexical == 0 or margin == 0:
            # No net textual advantage or exact tie. Keep the old order
            # even if other pairs induce a cycle.
            edges.append((float("inf"), i, j))
        elif margin > 0:
            edges.append((margin, i, j))
        else:
            edges.append((-margin, j, i))
    return _ranked_pairs(len(raw), edges)


def rank(x, local):
    result = list(x["seeds"])
    groups = {}
    for position, seed in enumerate(result):
        groups.setdefault(x["docs"][seed], []).append(position)
    query = _features(x["text"])
    for slots in groups.values():
        if len(slots) == 1:
            continue
        keys = [result[i] for i in slots]
        evidence = [query & _features(x["chunks"][key]) for key in keys]
        order = _order(evidence, [x["raw"][key] for key in keys])
        for slot, index in zip(slots, order, strict=True):
            result[slot] = keys[index]
    return result
