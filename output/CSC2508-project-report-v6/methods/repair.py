"""r012 A1. Expand original CA singletons by at most one chunk per side."""


def plan(x):
    lengths = x["lengths"]
    windows = []
    for lo, hi in x["groups"]:
        if hi - lo > 1:
            windows.extend([(lo, hi)] * (hi - lo))
            continue

        # Two wrapper tokens and one marker per chunk, including the target.
        remaining = x["cap"] - (lengths[lo] + 3)
        left = lengths[lo - 1] + 1 if lo else None
        right = lengths[hi] + 1 if hi < len(lengths) else None
        if left is not None and right is not None and left + right <= remaining:
            windows.append((lo - 1, hi + 1))
        elif left is not None and left <= remaining and (right is None or left <= right):
            windows.append((lo - 1, hi))
        elif right is not None and right <= remaining:
            windows.append((lo, hi + 1))
        else:
            windows.append((lo, hi))
    return windows
