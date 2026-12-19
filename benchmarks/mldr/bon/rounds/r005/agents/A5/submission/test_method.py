import importlib.util
from copy import deepcopy
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location("a5", Path(__file__).with_name("method.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def make_input():
    # Corpus order deliberately differs from seed order.
    seeds = ["alpha_doc_x", "alpha_doc_y", *[f"other{i}_x" for i in range(8)]]
    raw = {"alpha_doc_y": .892, "alpha_doc_x": .900}
    raw.update({s: .870 - i * .01 for i, s in enumerate(seeds[2:])})
    near = {}
    for c in seeds:
        d = m._doc(c)
        if d == "alpha_doc":
            near[c] = ["alpha_doc_y", "alpha_doc_x"]
        else:
            near[c] = [c, d + "_y"]
            raw[d + "_y"] = .75
    x = dict(seeds=seeds, text="Who wrote this?", near=near, raw=raw, tokens={})
    local = {c: raw[c] for c in m.plan(x)}
    local.update(alpha_doc_x=.897, alpha_doc_y=.894)
    return x, local


def test_k_request_only_and_full_slots():
    x, local = make_input()
    assert m.plan(x) == x["seeds"] + [f"other{i}_y" for i in range(4)]
    before = deepcopy((x, local))
    full = m.order(x, local)
    assert len(full) == len(set(full)) == 14
    assert set(full) == set(local)
    assert list(map(m._doc, full)) == list(map(m._doc, m._fixed_slots(x, local)))
    assert m.rank(x, local) == full[:10]
    assert (x, local) == before
    with pytest.raises(KeyError):
        m.rank(x, {})


def test_consensus_can_be_overruled():
    x, local = make_input()
    for mode in ("H", "D", "L"):
        assert m._arrange(x, local, mode)[:2] == ["alpha_doc_x", "alpha_doc_y"]
    assert m.order(x, local)[:2] == ["alpha_doc_y", "alpha_doc_x"]


@pytest.mark.parametrize("text", ["Which event occurred in 2025?", "one " * 12])
def test_specific_query_preserves_h(text):
    x, local = make_input()
    x["text"] = text
    assert m.order(x, local) == m._fixed_slots(x, local)


@pytest.mark.parametrize("l_one,l_two", [(.91, .88), (.897, .897), (.897, .898), (.90, .891)])
def test_preserve_large_or_ambiguous_or_widening_gap(l_one, l_two):
    x, local = make_input()
    local.update(alpha_doc_x=l_one, alpha_doc_y=l_two)
    assert m.order(x, local) == m._fixed_slots(x, local)


def test_third_competitor_and_strict_gap():
    ids = ["a", "b", "c"]
    raw = {"a": .90, "b": .892, "c": .85}
    local = {"a": .897, "b": .894, "c": .898}
    assert not m._challenge(ids, raw, local, "Short?")
    local["c"] = .85
    diff = (2 * raw["a"] + local["a"]) - (2 * raw["b"] + local["b"])
    assert not m._challenge(ids, raw, local, "Short?", limit=diff)
    assert m._challenge(ids, raw, local, "Short?")


def test_ties_use_raw_not_seed_order():
    x, local = make_input()
    x["raw"]["alpha_doc_y"] = x["raw"]["alpha_doc_x"]
    local["alpha_doc_y"] = local["alpha_doc_x"]
    for mode in ("H", "D", "L", "final"):
        assert m._arrange(x, local, mode)[:2] == ["alpha_doc_y", "alpha_doc_x"]


def test_near_changes_only_document_slots():
    x, local = make_input()
    original = m.order(x, local)
    x["near"]["alpha_doc_x"].reverse()
    x["tokens"] = {c: 100 for c in x["raw"]}
    changed = m.order(x, local)
    for doc in set(map(m._doc, original)):
        assert [c for c in original if m._doc(c) == doc] == [c for c in changed if m._doc(c) == doc]


def test_gain_uses_true_max_and_extra_ties_are_stable():
    x, _ = make_input()
    x["raw"]["alpha_doc_y"] = .90000001
    assert m._gains(x)["alpha_doc"] == .90000001 - x["raw"][x["seeds"][-1]]
    for c in x["seeds"][2:]:
        x["raw"][c] = .8
    assert m.plan(x) == x["seeds"] + [f"other{i}_y" for i in range(4)]
