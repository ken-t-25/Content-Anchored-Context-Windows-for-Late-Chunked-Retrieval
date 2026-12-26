"""Synthetic boundary cases for the two fixed branches."""
import importlib.util
import json
import math
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("r004_a6_method", HERE / "method.py")
method = importlib.util.module_from_spec(spec)
spec.loader.exec_module(method)


def make_x(raw, seeds):
    near = {}
    for seed in seeds:
        doc = seed.rsplit("_", 1)[0]
        group = [c for c in raw if c.rsplit("_", 1)[0] == doc]
        i = group.index(seed)
        near[seed] = group[max(0, i-1):i+2]
    assert len(seeds) == len(set(seeds)) == 10
    assert set(raw) == {c for group in near.values() for c in group}
    return dict(raw=raw, seeds=seeds, near=near)


def test_frozen_configuration():
    cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    assert cfg["open_gap_lte"] == method.GAP == 0.025
    assert cfg["extra_neighbors"] == method.NEIGHBORS == 4
    assert cfg["document_start_bonus"] == method.BONUS == 0.06
    assert cfg["closed_margin"] == method.MARGIN == 0.03


def test_exact_switch_and_corpus_ties():
    raw = {f"doc_{i}_0": 0.0 for i in range(10)}
    seeds = list(reversed(raw))
    x = make_x(raw, seeds)
    assert method.plan(x) == seeds
    assert method.rank(x, raw.copy()) == list(raw)
    raw[seeds[0]] = 0.025
    assert method.plan(x) == seeds
    raw[seeds[0]] = math.nextafter(0.025, math.inf)
    assert method.plan(x) == []
    assert method.rank(x, object()) == [seeds[0]] + list(raw)[:-1]


def test_four_neighbors_gain_and_stable_cutoff():
    raw = {"a_0": .50, "a_1": .39, "b_0": .49, "b_1": .1, "c_0": .44,
           "c_1": .39, "g_0": .4, "g_1": .399, "f_0": .4, "f_1": .399,
           "e_0": .4, "e_1": .399, "d_0": .4, "h_0": .4, "i_0": .4, "j_0": .4}
    seeds = [f"{d}_0" for d in "abcdefghij"]
    x = make_x(raw, seeds)
    k = seeds + ["a_1", "c_1", "g_1", "f_1"]
    assert method.plan(x) == k
    local = dict.fromkeys(k, .0)
    ranked = method.rank(x, local)
    assert len(set(ranked)) == len(ranked) == 10
    assert set(ranked) <= set(k)
    del local["f_1"]
    with pytest.raises(KeyError):
        method.rank(x, local)


@pytest.mark.parametrize("lead_first,neighbor_local", [(False, .185), (True, .235)])
def test_bonus_uses_first_seed_but_gain_uses_maximum(lead_first, neighbor_local):
    filler = {f"fill_{i}_0": .4 for i in range(7)}
    raw = {"pre_fix_0": .48, "pre_fix_1": .49,
           "other_entry_0": .50, "other_entry_1": .45, **filler}
    pair = ["pre_fix_0", "pre_fix_1"]
    seeds = ["other_entry_0", *(pair if lead_first else reversed(pair)), *filler]
    x = make_x(raw, seeds)
    assert method.plan(x) == seeds + ["other_entry_1"]
    local = dict.fromkeys(raw, -.5)
    local.update(pre_fix_0=.2, pre_fix_1=.2, other_entry_1=neighbor_local)
    # The non-seed inherits its document's bonus. The other document's
    # position bonus changes with seed order, but its best raw score does not.
    assert method.rank(x, local)[:3] == ["pre_fix_1", "other_entry_1", "pre_fix_0"]


def test_closed_inclusive_floor_no_local_and_seed_retention():
    filler = {f"fill_{i}_0": .4 for i in range(8)}
    raw = {"a_0": .7, "a_1": .4 - .03, "b_0": .6,
           "b_1": math.nextafter(.4 - .03, -math.inf), **filler}
    seeds = ["a_0", "b_0", *reversed(filler)]
    x = make_x(raw, seeds)
    assert method.plan(x) == []
    assert method.rank(x, object()) == ["a_0", "b_0", "a_1", *list(filler)[:-1]]
    raw.pop("a_1")
    raw.pop("b_1")
    raw[seeds[2]] = .3
    assert set(method.rank(make_x(raw, seeds), object())) == set(seeds)
