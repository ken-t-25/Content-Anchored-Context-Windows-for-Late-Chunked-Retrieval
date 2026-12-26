"""Small artificial examples exercising the frozen A1 rules."""
from importlib.util import module_from_spec, spec_from_file_location
from math import nextafter
from pathlib import Path

import pytest


spec = spec_from_file_location("r002_a1_method", Path(__file__).with_name("method.py"))
method = module_from_spec(spec)
spec.loader.exec_module(method)


def fixture_x():
    seeds = ["a_b_2", "a_b_3"] + [f"a_{i}_1" for i in range(8)]
    raw = {"a_b_1": 0.5 - 0.03, "a_b_4": nextafter(0.5 - 0.03, 0)}
    raw.update(dict.fromkeys(reversed(seeds), 0.5))
    raw.update({"a_b_2": 0.625, "a_b_3": 0.5625})
    return {"raw": raw, "seeds": seeds}


def test_boundary_and_unique_seeds():
    x = fixture_x()
    assert method.plan(x) == ["a_b_1", *reversed(x["seeds"])]


def test_bonus_uses_best_seed_and_last_suffix():
    x = fixture_x()
    local = dict.fromkeys(method.plan(x), 0.0)
    local["a_7_1"] = 0.25
    plain = method.order(x, local, False)
    ranked = method.rank(x, local)
    assert plain[0] == "a_7_1" and plain[-1] == "a_b_1"
    assert ranked[:4] == ["a_b_2", "a_b_3", "a_b_1", "a_7_1"]
    assert len(set(ranked)) == len(ranked) == 10
    assert "a_b_4" not in ranked


def test_ties_follow_corpus_even_if_local_reversed():
    x = fixture_x()
    x["raw"] = dict.fromkeys(x["raw"], 0.5)
    local = dict.fromkeys(reversed(method.plan(x)), 0.0)
    assert method.rank(x, local) == list(x["raw"])[:10]


def test_only_seeds_and_negative_scores():
    x = fixture_x()
    x["raw"] = dict.fromkeys(x["seeds"], -0.75)
    local = dict.fromkeys(method.plan(x), -0.5)
    assert method.rank(x, local) == x["seeds"]


def test_local_request_mismatch():
    x = fixture_x()
    for keys in (x["seeds"], x["raw"]):
        with pytest.raises(ValueError):
            method.rank(x, dict.fromkeys(keys, 0.0))
