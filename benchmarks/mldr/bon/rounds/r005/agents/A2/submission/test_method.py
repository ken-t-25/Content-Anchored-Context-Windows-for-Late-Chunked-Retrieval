"""Synthetic tests. No panel or identifiers from the exploration set."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location("r005_a2", Path(__file__).with_name("method.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def sample():
    # The suffix is opaque. Only near indicates which vertices are adjacent.
    seeds = ["same_doc_u", "same_doc_v"] + [f"s{i}_k" for i in range(8)]
    near = {s: [s, s+"r"] for s in seeds}
    near[seeds[0]] = ["same_doc_p", seeds[0], "same_doc_q"]
    near[seeds[1]] = ["same_doc_w", seeds[1], "same_doc_x"]
    raw = {s: 0.5 for s in seeds}
    raw.update({c: 0.3 for s in seeds for c in near[s] if c not in seeds})
    raw.update(same_doc_u=0.90, same_doc_v=0.89, same_doc_w=0.40)
    x = dict(raw=raw, seeds=seeds, near=near)
    local = {c: raw[c] for c in m.plan(x)}
    return x, local


def test_plan_uses_first_ten_then_stable_margin_with_tiny_reversal():
    x, _ = sample()
    x["raw"]["same_doc_v"] = 0.900001
    c = "s0_kr"
    x["raw"][c] = 0.7000005
    assert m.doc("same_doc_v") == "same_doc"
    assert m.plan(x) == x["seeds"] + ["same_doc_w", "same_doc_p", "same_doc_q", "same_doc_x"]


def test_plan_does_not_invent_missing_neighbors_and_ties_are_corpus_order():
    x, _ = sample()
    x["raw"] = {s: 1.0 for s in reversed(x["seeds"])}
    x["near"] = {s: [s] for s in x["seeds"]}
    assert m.plan(x) == x["seeds"]
    assert m.order(x, x["raw"]) == list(x["raw"])


def test_edge_direction_repetitions_and_missing_edges():
    x = {"seeds": ["a", "b"], "near": {"a": ["a", "b"], "b": ["a", "b", "c"]}}
    assert m.edges(x, ["a", "b", "c", "d"]) == {
        "a": {"b"}, "b": {"a", "c"}, "c": {"b"}, "d": set()}
    assert m.edges(x, ["a", "b"]) == {"a": {"b"}, "b": {"a"}}


def test_transfer_and_corroboration():
    raw = {"a": .9, "b": .7, "c": .65}
    local = {"a": .9, "b": .85, "c": .86}
    adj = {"a": {"b", "c"}, "b": {"a"}, "c": {"a"}}
    assert m.transfer("b", "a", raw, local) == pytest.approx(.15)
    assert m.adjustment("a", adj, raw, local, "credit") == pytest.approx(.21)
    assert m.adjustment("a", adj, raw, local, "corroborated") == pytest.approx(.05)
    local["a"] = .84
    assert m.adjustment("a", adj, raw, local, "corroborated") == 0
    assert m.adjustment("a", {"a": set()}, raw, local, "both") == 0


def test_request_view_preservation_and_full_slots():
    x, local = sample()
    before = deepcopy((x, local))
    candidate = m.order(x, local)
    assert (x, local) == before
    assert sorted(candidate) == sorted(m.plan(x))
    assert m.rank(x, local) == candidate[:10]
    h = m.rerank(x, local, "H")
    assert list(map(m.doc, h)) == list(map(m.doc, candidate))
    with pytest.raises(KeyError):
        m.order(x, {c: v for c, v in local.items() if c != "same_doc_w"})


def test_refill_can_bring_back_eleventh_and_preserves_slots():
    h = ["a_x"] + [f"b_{i}" for i in range(9)] + ["a_y"]
    scores = dict.fromkeys(h, 1.0)
    scores["a_y"] = 2.0
    assert m.refill(h, h, scores) == ["a_y", *h[1:-1], "a_x"]


def test_first_seed_only_for_h_and_order_uses_no_orientation_or_length_signal():
    x, local = sample()
    x["raw"]["s0_k"] = .895
    local["s0_k"] = .895
    x["near"]["same_doc_v"] = ["same_doc_v", "same_doc_w", "same_doc_x"]
    assert m.rerank(x, local, "H")[0] == "s0_k"
    x["near"]["same_doc_u"] = ["same_doc_u", "same_doc_p", "same_doc_q"]
    assert m.rerank(x, local, "H")[0] == "same_doc_u"
    assert m.order(x, local)[0] == "same_doc_u"

def test_local_excess_accounts_for_raw_difference_and_never_stacks_two_edges():
    adj = {"a": {"b", "c"}}
    raw = {"a": .85, "b": .88, "c": .77}
    local = {"a": .86, "b": .90, "c": .88}
    # Excesses are .01 at b and .02 at c. Charge the larger once.
    assert m.adjustment("a", adj, raw, local, "local_excess") == pytest.approx(-.02)
    assert m.adjustment("a", {"a": set()}, raw, local, "local_excess") == 0.0
    assert m.adjustment("a", {"a": {"b"}}, raw, local, "local_excess") == pytest.approx(-.01)


def test_both_endpoint_winners_can_miss():
    x, local = sample()
    local.update(same_doc_u=.80, same_doc_v=.815, same_doc_p=.82)
    assert m.rerank(x, local, "D")[0] == "same_doc_u"
    assert m.rerank(x, local, "L")[0] == "same_doc_p"
    assert m.rerank(x, local, "H")[0] == "same_doc_u"
    assert m.rank(x, local)[0] == "same_doc_v"

