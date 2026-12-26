"""Synthetic, label-free checks for r002 A2."""
import copy
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("r002_a2", Path(__file__).with_name("method.py"))
method = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(method)


def example():
    seeds = ["first_doc_0", "next_doc_0"] + [f"lower_{i}_0" for i in range(8)]
    raw = dict(zip(seeds, [.9, .6] + [.5] * 8, strict=True))
    raw.update(first_doc_1=.5 - .03, first_doc_2=.5 - .03001, next_doc_1=.48)
    return dict(seeds=seeds, raw=raw)


def test_margin_and_stability():
    x = example()
    pristine = copy.deepcopy(x)
    used = method.plan(x)
    assert used == x["seeds"] + ["first_doc_1", "next_doc_1"]
    local = dict.fromkeys(reversed(used), 0.)
    assert (
        method.rank(x, local) == ["first_doc_0", "next_doc_0", "first_doc_1", "next_doc_1"]
        + x["seeds"][2:8])
    assert x == pristine


def test_runner_up_cap_and_same_source_order():
    x = example()
    local = dict.fromkeys(method.plan(x), 0.)
    # The raw leader is ahead by .30. A .10 F advantage beats the
    # capped lead of .09 but a .08 advantage does not.
    local["next_doc_0"] = .70
    assert method.rank(x, local)[0] == "next_doc_0"
    local["next_doc_0"] = .68
    assert method.rank(x, local)[0] == "first_doc_0"
    local["first_doc_1"] = 1.
    assert method.rank(x, local)[0] == "first_doc_1"


def test_no_silent_missing_score():
    x = example()
    with pytest.raises(KeyError):
        method.rank(x, dict.fromkeys(x["seeds"], 0.))


def test_all_tied_single_source():
    seeds = [f"one_doc_{i}" for i in range(10)]
    order = list(reversed(seeds + ["one_doc_10"]))
    x = dict(seeds=seeds, raw=dict.fromkeys(order, .55))
    assert method.rank(x, dict.fromkeys(reversed(order), .4)) == order[:10]


def test_runner_up_is_a_different_document():
    x = example()
    x["seeds"][1] = "first_doc_3"
    del x["raw"]["lower_0_0"]
    x["seeds"][2] = "next_doc_0"
    x["raw"]["first_doc_3"] = .85
    local = dict.fromkeys(method.plan(x), 0.)
    local["next_doc_0"] = .7
    assert method.rank(x, local)[0] == "next_doc_0"
