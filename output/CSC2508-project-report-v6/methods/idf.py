"""r017 A1. Within-document, smoothed lexical support for normalized MaxSim."""

import math
import re
import unicodedata
from collections import Counter, defaultdict

_WEIGHT = 0.25
_K1 = 1.2
_B = 0.5
_WORD = re.compile(r"[^\W_]+")
_STOP = frozenset(
    "a an and are as at be been being by did do does for from had has have how "
    "in is it of on or that the to was were what when where which who why with".split()
)


def _words(text):
    folded = unicodedata.normalize("NFKC", text).casefold()
    return (match.group() for match in _WORD.finditer(folded))


def plan(x):
    return []


def _order(ids, query, raw, chunks):
    # Only query-word frequencies are needed, but length includes all words.
    counts, lengths = {}, {}
    df = Counter()
    for key in ids:
        tf = Counter()
        size = 0
        for word in _words(chunks[key]):
            size += 1
            if word in query:
                tf[word] += 1
        counts[key], lengths[key] = tf, size
        df.update(tf.keys())

    m = len(ids)
    terms = [
        (word, math.log((m + 1) / (df[word] + 1)) / math.log1p(m))
        for word in sorted(df)
        if df[word] < m
    ]
    if not terms:
        return ids

    # A distinguishing term occurs somewhere, so mean_length is positive.
    mean_length = sum(lengths.values()) / m

    def score(key):
        tf = counts[key]
        k = _K1 * (1 - _B + _B * lengths[key] / mean_length)
        evidence = math.fsum(idf * tf[w] / (tf[w] + k) for w, idf in terms)
        return raw[key] + _WEIGHT * evidence / len(query)

    return sorted(ids, key=score, reverse=True)


def rank(x, local):
    seeds = x["seeds"]
    result = list(seeds)
    slots = defaultdict(list)
    for pos, key in enumerate(seeds):
        slots[x["docs"][key]].append(pos)

    query = frozenset(_words(x["text"])) - _STOP
    if not query:
        return result
    for positions in slots.values():
        if len(positions) < 2:
            continue
        ids = [seeds[pos] for pos in positions]
        ordered = _order(ids, query, x["raw"], x["chunks"])
        for pos, key in zip(positions, ordered, strict=True):
            result[pos] = key
    return result
