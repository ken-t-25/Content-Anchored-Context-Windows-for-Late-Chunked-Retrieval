"""Synthetic contract checks for the A5 gate and both paths."""
import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("r002_a5_only", Path(__file__).with_name("method.py"))
method = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(method)


def example(gap):
    seeds = ["doc_a_3", "doc_b_1"] + [f"d{i}_1" for i in range(8)]
    raw = dict(zip(seeds, [gap, 0.0, -.01, -.014, -.016, -.019, -.021, -.023, -.024, -.025]))
    raw["doc_a_4"] = raw[seeds[-1]] - .03
    raw["doc_b_2"] = raw["doc_a_4"] - 1e-9
    return {"seeds": seeds, "raw": raw}


def test_inclusive_gate_and_pool_boundary():
    x = example(.025)
    wanted = x["seeds"] + ["doc_a_4"]
    assert method.plan(x) == wanted
    local = {k: x["raw"][k] for k in wanted}
    local["doc_a_4"] = .19
    ranked = method.rank(x, local)
    assert ranked[0] == "doc_a_4"
    assert len(set(ranked)) == len(ranked) == 10
    assert set(ranked) <= set(wanted)


def test_zero_requests_still_uses_raw_neighbor_and_last_separator():
    x = example(.025000001)
    assert method.plan(x) == []
    ranked = method.rank(x, {})
    assert ranked[:5] == ["doc_a_3", "doc_b_1", "d0_1", "d1_1", "doc_a_4"]
    assert len(set(ranked)) == len(ranked) == 10
    assert "doc_b_2" not in ranked


def test_ties_keep_corpus_order_even_with_reversed_local():
    x = example(.0)
    x["raw"] = {k: .25 for k in reversed(x["raw"])}
    planned = method.plan(x)
    local = {k: .1 for k in reversed(planned)}
    assert method.rank(x, local) == list(x["raw"])[:10]


def test_bad_local_keys_are_rejected():
    with pytest.raises(ValueError):
        method.rank(example(.02), {})
    with pytest.raises(ValueError):
        method.rank(example(.04), {"doc_a_3": .8})


def test_only_seeds_and_off_ties():
    x = example(.08)
    x["raw"] = {k: (.08 if k == "doc_a_3" else .0) for k in reversed(x["seeds"])}
    assert method.rank(x, {}) == ["doc_a_3", *reversed(x["seeds"][1:])]
