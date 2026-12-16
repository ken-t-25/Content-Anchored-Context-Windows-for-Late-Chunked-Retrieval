"""Boundary resynchronization on ordered, retained retrieval chunk IDs."""
from itertools import chain


def split_layout(ids, ends):
    """Decode recorded counts. A repeated ID would make comparisons ambiguous."""
    if not ends or any(not isinstance(size, int) or size <= 0 for size in ends):
        raise ValueError("Expected positive group sizes")
    if sum(ends) != len(ids) or len(set(ids)) != len(ids):
        raise ValueError("Layout is not a partition of the supplied IDs")
    groups = []
    offset = 0
    for n in ends:
        groups.append(tuple(ids[offset:offset+n]))
        offset += n
    return groups


def matching_tail(before, after, downstream):
    """Count complete groups preserved at the end of both snapshots.

    Only allow a group wholly inside the unchanged downstream suffix. A common
    cut alone does not imply all later boundaries realign for ordinal policies.
    Inputs must have identical downstream IDs, tokens and order.
    """
    count = 0
    for left, right in zip(reversed(before),reversed(after)):
        if len(left) + count > downstream or left != right:
            break
        count += len(left)
    return count


def distance(before, after, downstream, sizes, anchors, changed):
    """Distance is to the first cut after which the entire remaining grouping agrees."""
    n = len(downstream)
    for groups in (before,after):
        flat = list(chain.from_iterable(groups))
        if n and flat[-n:] != list(downstream):
            raise ValueError("Unaligned retained suffix")
    preserved = matching_tail(before,after,n)
    d = n - preserved
    first = next((j for j,k in enumerate(downstream,1) if k in anchors), None)
    exposure = ("empty" if n==0 else "absent" if first is None else
                "terminal" if first==n else "observable")
    indices = [j for j,k in enumerate(downstream,1) if k in changed]
    reach = max(indices,default=0)
    if reach>d:
        raise ValueError("Unexpected write inside an unchanged group suffix")
    return dict(downstream=n, anchor_exposure=exposure, next_anchor=first,
                sync_chunks=d if preserved else None, sync_tokens=sum(sizes[k] for k in downstream[:d]) if preserved else None,
                capped_distance=d, preserved=preserved, synchronized=int(bool(preserved)),
                writes_downstream=len(indices), reach=reach, protected=n-first if first else 0,
                protected_writes=sum(j>first for j in indices) if first else 0)
