"""Experimental local repair of content-defined groups, independent of the GPU timing path."""
from bisect import bisect_left
from itertools import accumulate


def repair(groups, order, lengths, anchors, cap, start, removed, added):
    """Repack a known contiguous edit, then splice at the first common cut.

    Inputs are a valid old partition and the new IDs, lengths and anchor flags.
    start is the count of retained chunks before the edit. Retained chunks must
    have the same IDs, tokens and flags, and the same cap and special tokens.
    This is inapplicable to masks tied to ordinal positions. The counter measures
    chunks inspected by the packing loop, including any capacity lookahead.
    It excludes already supplied metadata, the cut index and result assembly.
    """
    ends = tuple(accumulate(map(len, groups)))
    if (not ends or not order or min(start,removed,added)<0 or start+removed>ends[-1]
            or len(order)!=ends[-1]+added-removed or cap<3):
        raise ValueError("Invalid edit dimensions")
    cuts = {e:j+1 for j,e in enumerate(ends)}
    first = bisect_left(ends,start)
    # A cut forced by the previous chunk's anchor survives. A capacity-only
    # cut can disappear when the following chunk shrinks, so include its left group.
    if start and start in cuts and order[start-1] in anchors:
        first += 1
    left = ends[first-1] if first else 0
    result = list(groups[:first])
    stop = start+added
    inspected = 0
    used = 0

    def resume(cut):
        old_cut = cut-added+removed
        if cut>=stop and cut<len(order) and old_cut in cuts:
            result.extend(groups[cuts[old_cut]:])
            return True
        return False

    if resume(left):
        return result, inspected
    for i in range(left,len(order)):
        key = order[i]
        size = lengths[key]
        inspected += 1
        if not 0<size<=8190:
            raise ValueError("Chunk outside the supported model budget")
        if used and used+size>cap-2:
            result.append(tuple(order[left:i]))
            if resume(i):
                return result, inspected
            left, used = i, 0
        used += size
        if key in anchors:
            left_end = i+1
            result.append(tuple(order[left:left_end]))
            if resume(left_end):
                return result, inspected
            left, used = left_end, 0
    if left<len(order):
        result.append(tuple(order[left:]))
    return result, inspected
