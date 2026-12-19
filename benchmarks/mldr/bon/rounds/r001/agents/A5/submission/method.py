"""A5. Request neighbors in reach of the tenth independent score."""
from statistics import median


MARGIN = 0.03


def allocate(x, margin, seed_count=10):
    """Rescore the seed prefix and every one-step outsider within margin."""
    raw, seeds = x["raw"], x["seeds"]
    cutoff = raw[seeds[-1]] - margin
    keep = set(seeds[:seed_count])
    seed_set = set(seeds)
    return [c for c in raw if c in keep or (c not in seed_set and raw[c] >= cutoff)]


def plan(x):
    return allocate(x, MARGIN)


def fuse(x, local, seed_count):
    """Lower-budget ablations only impute unrequested seeds, never outsiders."""
    seeds, raw = x["seeds"], x["raw"]
    if seed_count < len(seeds):
        shift = median(local[c] - raw[c] for c in seeds[:seed_count])
        missing = {c: raw[c] + shift for c in seeds[seed_count:]}
        local = {**missing, **local}
    return sorted((c for c in raw if c in local),
                  key=lambda c: 2 * raw[c] + local[c], reverse=True)[:10]


def rank(x, local):
    if set(local) != set(plan(x)):
        raise ValueError("Expected exactly the planned scores")
    return fuse(x, local, 10)
