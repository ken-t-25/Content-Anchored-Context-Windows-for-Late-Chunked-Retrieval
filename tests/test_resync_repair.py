"""Properties for cached group splicing and observable downstream tails."""
from random import Random
import pytest

from scripts.calibrate_mldr_lengths import boundaries
from scripts.resync_repair import repair
from scripts.mldr_resync_metrics import distance,split_layout


def pack(order,sizes,anchors,cap):
    groups=[]
    j=0
    for end in boundaries([sizes[i] for i in order],[i in anchors for i in order],cap):
        groups.append(tuple(order[j:end]))
        j=end
    return groups


def test_capacity_boundary_can_disappear():
    old=[("a",),("b","c"),("d",)]
    # Body budget 5. Removing b frees enough space for c to join a.
    new,scanned=repair(old,list("acd"),dict(a=4,c=1,d=4),{"c"},7,1,1,0)
    assert new==[("a","c"),("d",)] and scanned==2


def test_anchor_and_no_anchor_censoring():
    old=[("x","y"),("z",)]
    new=[("y",),("z",)]
    sizes=dict(y=3,z=9)
    a=distance(old,new,["y","z"],sizes,{"y"},{"y"})
    assert (a["anchor_exposure"],a["sync_chunks"],a["sync_tokens"],a["protected_writes"])==("observable",1,3,0)
    b=distance(old,[("y","z")],["y","z"],sizes,{"z"},{"z"})
    assert b["anchor_exposure"]=="terminal" and b["sync_chunks"] is None and b["capped_distance"]==2
    assert distance(old,new,[],sizes,set(),set())["anchor_exposure"]=="empty"
    with pytest.raises(ValueError):
        distance(old,new,["y","z"],sizes,{"y"},{"z"})
    with pytest.raises(ValueError):
        split_layout(["a","a"],[1,1])


def test_repair_matches_full_partition_for_random_edits():
    rng=Random(2508)
    for _ in range(2500):
        n=rng.randint(1,40)
        ids=list(range(n))
        cap=rng.randint(6,60)
        sizes={k:rng.randint(1,20) for k in ids}
        anchors={k for k in ids if rng.random()<.16}
        before=pack(ids,sizes,anchors,cap)
        start=rng.randint(0,n)
        removed=rng.randint(0,min(5,n-start))
        added=rng.randint(int(removed==n or not removed),4)
        new_keys=[start] if removed and added==1 else list(range(n,n+added))
        new=ids[:start]+new_keys+ids[start+removed:]
        anchors.difference_update(ids[start:start+removed])
        anchors.update(k for k in new_keys if rng.random()<.25)
        sizes.update({k:rng.randint(1,20) for k in new_keys})
        proposed,inspected=repair(before,new,sizes,anchors,cap,start,removed,added)
        assert proposed==pack(new,sizes,anchors,cap)
        assert 0<=inspected<=len(new)


def test_reject_bad_dimensions():
    with pytest.raises(ValueError):
        repair([("a",)],["a"],{"a":1},set(),10,2,0,0)
