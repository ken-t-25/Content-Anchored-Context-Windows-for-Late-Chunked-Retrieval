import copy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

spec = spec_from_file_location("r001_a1", Path(__file__).with_name("method.py"))
method = module_from_spec(spec)
spec.loader.exec_module(method)


def fixture(values):
    raw = {f"c{i}": score for i, score in enumerate(values)}
    return {"raw": raw, "seeds": sorted(raw, key=raw.get, reverse=True)[:10]}


def test_ties_and_plan():
    x = fixture([.5] * 14)
    local = dict(reversed(list(x["raw"].items())))
    prior = copy.deepcopy((x, local))
    assert method.plan(x) == list(x["raw"])
    assert method.rank(x, local) == list(x["raw"])[:10]
    assert prior == (x, local)


def test_extreme_gap_overrides_opposite_context():
    x = fixture([1., -.9] + [-1.] * 10)
    local = {c: -v for c, v in x["raw"].items()}
    assert method.rank(x, local)[0] == x["seeds"][0]


def test_small_gaps_allow_complete_reversal_and_new_neighbors():
    x = fixture([.9 - i * .0001 for i in range(14)])
    local = {c: i * .05 for i, c in enumerate(x["raw"])}
    assert method.rank(x, local) == list(reversed(x["raw"]))[:10]


def test_guard_threshold_both_sides():
    x = fixture([.75, .625] + [.1] * 10)
    threshold = (method.RAW_WEIGHT + method.GAP_WEIGHT) * .125
    for epsilon, winner in ((-.001, "c0"), (0., "c0"), (.001, "c1")):
        local = dict.fromkeys(x["raw"], 0.)
        local["c1"] = threshold + epsilon
        assert method.rank(x, local)[0] == winner


def test_missing_context_is_not_replaced():
    x = fixture([.75] * 12)
    local = dict(x["raw"])
    del local["c11"]
    with pytest.raises(KeyError):
        method.rank(x, local)
