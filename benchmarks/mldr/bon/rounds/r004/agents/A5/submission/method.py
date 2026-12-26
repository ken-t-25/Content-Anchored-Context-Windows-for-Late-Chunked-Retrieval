"""r004 A5. Question form breaks close ties with a verified lead seed."""


def doc(chunk):
    return chunk.rsplit("_", 1)[0]


def _priors(x):
    seeds, raw = x["seeds"], x["raw"]
    cutoff = raw[seeds[-1]]
    gains, positions = {}, {}
    for c in seeds:
        d = doc(c)
        gains[d] = max(gains.get(d, 0.0), raw[c] - cutoff)
        positions.setdefault(d, 0.06 if x["near"][c][0] == c else 0.0)
    return gains, positions


def plan(x):
    seeds, raw = x["seeds"], x["raw"]
    gains, _ = _priors(x)
    extra = [c for c in raw if c not in seeds]
    extra.sort(key=lambda c: raw[c] + gains[doc(c)], reverse=True)
    return list(seeds) + extra[:4]


def base(x, local):
    """Return H scores in corpus order and H's full K-slot sequence."""
    gains, positions = _priors(x)
    prior = {d: 3 * gains[d] + positions[d] for d in gains}
    requested = set(plan(x))
    scores = {c: 2 * score + local[c] + prior[doc(c)]
              for c, score in x["raw"].items() if c in requested}
    return scores, sorted(scores, key=scores.get, reverse=True)


def refill(slots, scores):
    """Sort each document stably, preserving every document slot, even below 10."""
    groups = {}
    for c in scores:
        groups.setdefault(doc(c), []).append(c)
    queues = {d: iter(sorted(group, key=scores.get, reverse=True))
              for d, group in groups.items()}
    return [next(queues[doc(c)]) for c in slots]


def question(text):
    words = text.casefold().split()
    definition = tuple(words[:2]) in {
        ("what", "is"), ("who", "is"), ("who", "was"), ("where", "is")
    }
    return len(words), definition, any(c.isdigit() for c in text)


def bonus(text):
    n, definition, number = question(text)
    if not n or number:
        return 0.0
    if n < 8:
        return 0.06
    return 0.03 if definition and n < 12 else 0.0


def rerank(x, scores, slots, adjustment):
    # A neighbor is not assumed to be the lead without an observed near entry.
    if not adjustment:
        return list(slots)
    leads = {s for s in x["seeds"] if x["near"][s][0] == s}
    adjusted = {c: score + adjustment if c in leads else score
                for c, score in scores.items()}
    return refill(slots, adjusted)


def order(x, local):
    scores, slots = base(x, local)
    return rerank(x, scores, slots, bonus(x["text"]))


def rank(x, local):
    return order(x, local)[:10]
