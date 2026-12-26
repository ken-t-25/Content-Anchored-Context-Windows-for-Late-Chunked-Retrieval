"""Boundary tests use synthetic IDs and scores only."""

from math import isfinite

import pytest

import method as m


def fixture():
    seeds = ["one_doc_2", "second_2", "one_doc_3"] + [f"f{i}_2" for i in range(7)]
    # Neighbors precede seeds in corpus order. Exact dyadic scores exercise ties.
    raw = {"second_1": .375, "one_doc_1": .25, "f0_1": .375,
           "f0_3": .375, "f2_3": .375}
    raw.update(zip(seeds, [.875, .75, .625] + [.5] * 7, strict=True))
    return dict(raw=raw, seeds=seeds)


def test_plan_is_fixed_and_stable():
    x = fixture()
    assert m.doc("one_doc_1") == "one_doc"
    assert m.plan(x) == x["seeds"] + ["second_1", "one_doc_1", "f0_1", "f0_3"]


@pytest.mark.parametrize("best, expected", [
    ("one_doc_2", "same"), ("one_doc_1", "within"), ("second_1", "across"),
])
def test_conflict_and_gates(best, expected):
    x = fixture()
    local = {c: float(c == best) for c in m.plan(x)}
    assert m.conflict(x, local) == expected
    assert m.bonus(x, local, "doc_gate")["one_doc"] == (0 if expected == "across" else 1.125)
    assert m.bonus(x, local, "exact_gate")["one_doc"] == (1.125 if expected == "same" else 0)
    assert m.bonus(x, local, "half_gate")["one_doc"] == (.5625 if expected == "across" else 1.125)


def test_local_neighbor_and_distinct_witnesses():
    x = fixture()
    local = {c: .125 for c in m.plan(x)}
    local["one_doc_1"] = .875
    local["second_2"] = .625
    assert m.bonus(x, local, "blend_seed")["one_doc"] == .75
    assert m.bonus(x, local, "blend")["one_doc"] == 1.5
    assert m.bonus(x, local, "shared")["one_doc"] == .75
    assert m.bonus(x, local, "min_support")["second"] == .75
    assert m.bonus(x, local, "cross_blend")["one_doc"] == 1.125


def test_only_paid_candidates_and_document_wide_reward():
    x = fixture()
    local = {c: -x["raw"][c] for c in reversed(m.plan(x))}
    bonus = m.rewards(x, local)
    assert set(bonus) == {m.doc(c) for c in local}
    assert all(isfinite(v) for v in bonus.values())
    ranking = m.rank(x, local)
    assert len(set(ranking)) == len(ranking) == 10
    assert ranking == sorted([c for c in x["raw"] if c in local],
                             key=lambda c: -(x["raw"][c] + bonus[m.doc(c)]))[:10]


def test_single_document_tie_uses_corpus_order():
    ids = [f"s_{i}" for i in range(11)]
    x = dict(raw=dict.fromkeys(ids, .25), seeds=ids[1:])
    local = dict.fromkeys(m.plan(x), -.25)
    assert m.plan(x) == ids[1:] + ids[:1]
    assert m.rewards(x, local) == {"s": 0.}
    assert m.rank(x, local) == ids[:10]


@pytest.mark.parametrize("winner, weight", [
    ("one_doc_2", 3.), ("one_doc_1", 3.), ("second_1", 1.5)
])
def test_primary_discount_only_for_cross_document_conflict(winner, weight):
    x = fixture()
    local = {c: float(c == winner) for c in m.plan(x)}
    added = m.rewards(x, local)
    assert added == {d: weight * g for d, g in m.gains(x).items()}
    order = [c for c in x["raw"] if c in local]
    assert m.rank(x, local) == sorted(
        order, key=lambda c: -(2 * x["raw"][c] + local[c] + added[m.doc(c)])
    )[:10]
