"""Isolated synthetic checks for the frozen A6 contract."""
import importlib.util
import math
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("r003_a6", Path(__file__).with_name("method.py"))
a6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a6)


def example(gap=0.025):
    seeds = [f"doc_{i}_1" for i in range(10)]
    raw = dict.fromkeys(reversed(seeds), 0.0)
    raw[seeds[0]] = gap
    return {"seeds": seeds, "raw": raw}


def test_open_inclusive_and_stable_ties():
    x = example()
    x["raw"].update({f"doc_{i}_0": -0.01 for i in (7, 6, 5, 4, 3)})
    x["raw"]["doc_0_0"] = -0.03
    # D + g beats four higher-D neighbors, ties follow corpus order.
    req = x["seeds"] + ["doc_0_0", "doc_7_0", "doc_6_0", "doc_5_0"]
    assert a6.plan(x) == req
    local = dict.fromkeys(req, 0.0)
    assert a6.rank(x, local) == ["doc_0_1", "doc_0_0"] + x["seeds"][:1:-1]
    local["doc_5_0"] = 1.0
    assert a6.rank(x, local)[0] == "doc_5_0"


def test_closed_no_local_and_inclusive_margin():
    x = example(0.05)
    x["raw"]["doc_0_0"] = -0.03
    x["raw"]["doc_0_2"] = math.nextafter(-0.03, -1)
    assert a6.plan(x) == []
    assert a6.rank(x, {}) == ["doc_0_1", "doc_0_0"] + x["seeds"][:1:-1]
    with pytest.raises(ValueError):
        a6.rank(x, {"doc_0_2": 1})


def test_empty_and_short_neighbor_pools_and_repeated_source():
    x = example(0.0)
    assert a6.plan(x) == x["seeds"]
    assert a6.rank(x, dict(x["raw"])) == x["seeds"][::-1]
    x["seeds"][1] = "doc_0_2"
    del x["raw"]["doc_1_1"]
    x["raw"].update(doc_0_1=0.04, doc_0_2=0.03, doc_0_3=-0.01)
    assert a6.gains(x)["doc_0"] == 0.04
    assert a6.plan(x) == x["seeds"] + ["doc_0_3"]
    with pytest.raises(ValueError):
        a6.rank(x, dict.fromkeys(x["seeds"], 0.0))
    with pytest.raises(ValueError):
        a6.rank(x, {})


def test_first_two_chunks_determine_gate():
    assert a6.plan(example(math.nextafter(0.025, 1))) == []
    assert a6.plan(example(math.nextafter(0.025, 0))) == example()["seeds"]
