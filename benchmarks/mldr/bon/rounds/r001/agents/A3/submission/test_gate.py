"""Check the A3 gate and its only two legal outputs on artificial chunks."""
import importlib.util
from copy import deepcopy
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location("a3gate", Path(__file__).with_name("method.py"))
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def query(first=.85, second=.849, last=.84):
    seeds = [str(i) for i in range(10)]
    raw = {"left": .80}
    raw.update({c: second - (second - last)*(i-1)/8 if i else first
                for i,c in enumerate(seeds)})
    raw.update(right=.79, extra=.77)
    near = {c:[c] for c in seeds}
    near["0"] = ["left","0","1"]
    near["1"] = ["0","1","2"]
    near["2"] = ["1","2","right"]
    near["3"] = ["3","extra"]
    return dict(seeds=seeds, raw=raw, near=near)


def test_skip_without_neighbors_or_local():
    x = query(.98, .85, .80)
    del x["near"]
    assert gate.plan(x) == []
    assert gate.rank(x, {}) == x["seeds"]


def test_exact_cos3_dedup_and_order():
    x = query()
    snapshot = deepcopy(x)
    requested = gate.plan(x)
    assert requested == ["left", *x["seeds"], "right"]
    local = {c: .6 for c in reversed(requested)}
    local["right"] = .99
    assert gate.rank(x, local) == ["right", *x["seeds"][:9]]
    assert snapshot == x


def test_ties_use_corpus_order():
    x = query(.8125, .8125, .8125)
    x["raw"]["left"] = .8125
    local = {c: .5 for c in reversed(gate.plan(x))}
    assert gate.rank(x, local) == ["left", *x["seeds"][:9]]


def test_missing_or_unrequested_score_rejected():
    x = query()
    with pytest.raises(ValueError):
        gate.rank(x, {})
    with pytest.raises(ValueError):
        gate.rank(x, {c:.75 for c in x["raw"]})


def test_either_small_gap_enables_cos3():
    assert gate.plan(query(.90, .89, .80))
    assert gate.plan(query(.90, .87, .865))
    assert not gate.plan(query(.90, .87, .85))
    assert not gate.plan(query(.04, .02, 0.0))

