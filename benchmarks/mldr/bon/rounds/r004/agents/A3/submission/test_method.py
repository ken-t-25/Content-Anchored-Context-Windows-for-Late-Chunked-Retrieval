"""Synthetic contracts, including non-numeric IDs and hidden boundaries."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location("a3", Path(__file__).with_name("method.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def fixture(groups, seeds):
    near = {}
    raw = {}
    for group in groups:
        for i, c in enumerate(group):
            if c in seeds:
                near[c] = group[max(i-1, 0):i+2]
            raw[c] = 0.0
    return dict(raw=raw, seeds=seeds, near=near)


A = ["doc_A_q", "doc_A_r", "doc_A_s", "doc_A_t"]
B = ["doc_B_9", "doc_B_0", "doc_B_1"]
C = ["short_k", "short_j"]
S = ["single_o"]
SEEDS = A + B + C + S


def sample():
    x = fixture([A, B, C, S], SEEDS)
    return x, dict.fromkeys(SEEDS, 0.0)


def within(order, group):
    return [c for c in order if c in group]


def test_true_max_gap_and_stable_expansion_with_unrequested_local():
    groups = [[d+"_a", d+"_b", d+"_c"] for d in "abcde"]
    seeds = [c for group in groups for c in group[:2]]
    seeds[-3:] = ["e_a", "e_b", "d_b"]
    x = fixture(groups, seeds)
    x["raw"] = {c: 0.5 if c in seeds else 0.45 for c in x["raw"]}
    x["raw"]["e_b"] += 1e-7
    k = m.plan(x)
    assert k == seeds + ["e_c", "a_c", "b_c", "c_c"]
    local = dict.fromkeys(k, 0.0)
    h, _, _ = m.layout(x, local)
    assert h[:2] == ["e_b", "e_a"]
    assert m.order(x, local) == m.order(x, dict(local, d_c=object()))
    del local["e_a"]
    with pytest.raises(KeyError):
        m.order(x, local)


def test_h_bump_uses_first_seed_and_corpus_ties():
    x, local = sample()
    x["seeds"] = [A[1], A[0], *SEEDS[2:]]
    h, groups, scores = m.layout(x, local)
    assert h == B + C + S + A
    assert m.refill(h, groups, scores) == h
    assert m.plan(x) == x["seeds"]


@pytest.mark.parametrize("rival, gap, winner", [
    (1, 0.01, 0),
    (1, 0.02, 0),  # equal adjusted score, so corpus order wins
    (1, 0.03, 1),
    (2, 0.01, 2),  # non-adjacent
])
def test_lead_guard(rival, gap, winner):
    x, local = sample()
    local[A[rival]] = gap
    assert within(m.order(x, local), A)[0] == A[winner]


def test_only_observed_edges_and_true_adjacency():
    x, local = sample()
    x["near"].pop(A[0])
    x["near"].pop(A[-1])
    x["seeds"] = [c for c in SEEDS if c in x["near"]]
    local[A[1]] = 0.01
    local[A[-1]] = 0.02
    assert within(m.order(x, local), A) == [A[-1], A[1], A[0], A[2]]


def test_complete_k_slots_and_promotion_across_top_ten():
    neighbor = "short_i"
    x = fixture([A, B, [C[0], neighbor, C[1]], S], SEEDS)
    local = dict.fromkeys(m.plan(x), 0.2)
    local.update({neighbor: 0.0, C[1]: 0.05})
    saved = deepcopy((x, local))
    h, _, _ = m.layout(x, local)
    out = m.order(x, local)
    assert h[9:] == [C[1], neighbor]
    assert out[9:] == [neighbor, C[1]]
    assert len(out) == len(set(out)) == 11 and set(out) == set(m.plan(x))
    assert list(map(m.doc, h)) == list(map(m.doc, out))
    assert out[:10] == m.rank(x, local)
    assert saved == (x, local)


def test_interleaved_slots_and_singleton():
    x, local = sample()
    local.update({A[1]: 0.019, B[1]: 0.014, A[2]: 0.008, S[0]: 0.006})
    h, _, _ = m.layout(x, local)
    out = m.order(x, local)
    assert h[:4] == [A[1], B[1], A[2], S[0]]
    assert out[:4] == [A[0], B[0], A[1], S[0]]
    assert B[0] == within(out, B)[0]  # suffix 0 is deliberately not the start
    assert set(out) == set(SEEDS)
