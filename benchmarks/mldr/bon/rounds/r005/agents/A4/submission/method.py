"""r005 A4. Restrict the fixed boundary correction to broad English questions."""
import re
from collections import defaultdict

# Each tuple indicates whether the head and tail require the query signal,
# followed by whether the best non-head must be the head's right neighbour.
RULES = {
    "final": (True, True, True),
    "P": (False, False, True),
    "gate_head": (True, False, True),
    "gate_tail": (False, True, True),
    "wide_gate": (True, True, False),
    "wide_all": (False, False, False),
}
DETAIL_WORDS = frozenset(
    "after before during between according many much often number year "
    "percentage difference compared role".split()
)


def broad(text):
    words = re.findall(r"\w+", text.casefold())
    if not words or len(words) > 14 or any(c.isdigit() for c in text):
        return False
    if words[0] not in {"what", "who", "where"} or DETAIL_WORDS.intersection(words):
        return False
    return len(words) <= 10 or words[1] in {"is", "are"}


def document(chunk):
    return chunk.rsplit("_", 1)[0]


def gaps(x):
    raw, seeds = x["raw"], x["seeds"]
    floor = raw[seeds[9]]
    out = {}
    for seed in seeds:
        doc = document(seed)
        out[doc] = max(out.get(doc, 0.0), raw[seed] - floor)
    return out


def plan(x):
    raw, seeds = x["raw"], x["seeds"]
    g = gaps(x)
    extra = [c for c in raw if c not in seeds]
    extra.sort(key=lambda c: raw[c] + g[document(c)], reverse=True)
    return list(seeds) + extra[:4]


def rerank(x, local, name):
    """Order the entire requested K. The H document projection never changes."""
    g = gaps(x)
    near, raw = x["near"], x["raw"]
    first = {}
    for seed in x["seeds"]:
        first.setdefault(document(seed), seed)
    bonus = {d: 3 * g[d] + (0.06 if near[s][0] == s else 0.0) for d, s in first.items()}
    # Construct all stable sorts in corpus order, even if request order differs.
    requested = set(plan(x))
    chunks = [c for c in raw if c in requested]
    f = {c: 2 * raw[c] + local[c] for c in chunks}
    h = sorted(chunks, key=lambda c: f[c] + bonus[document(c)], reverse=True)
    if name == "H":
        return h
    if name in ("D", "L"):
        scores = raw if name == "D" else local
    else:
        gate_head, gate_tail, check_right = RULES[name]
        active = broad(x["text"]) if gate_head or gate_tail else True
        if not active and gate_head and gate_tail:
            return h
        scores = f.copy()
        groups = defaultdict(list)
        for c in chunks:
            groups[document(c)].append(c)
        for group in groups.values():
            if len(group) < 2:
                continue
            for c in group:
                if c not in near:
                    continue
                if (active or not gate_head) and near[c][0] == c:
                    runner = max((a for a in group if a != c), key=f.__getitem__)
                    if not check_right or (len(near[c]) > 1 and near[c][1] == runner):
                        scores[c] += 0.02
                if (active or not gate_tail) and near[c][-1] == c:
                    scores[c] -= 0.06

    by_document = defaultdict(list)
    for c in sorted(chunks, key=scores.__getitem__, reverse=True):
        by_document[document(c)].append(c)
    streams = {d: iter(group) for d, group in by_document.items()}
    return [next(streams[document(c)]) for c in h]


def order(x, local):
    """local contains exactly the scores requested by plan(x)."""
    return rerank(x, local, "final")


def rank(x, local):
    return order(x, local)[:10]
