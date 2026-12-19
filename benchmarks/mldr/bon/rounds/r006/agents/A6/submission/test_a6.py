"""Synthetic policies only. No labels, scores or identifiers from the panel."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("r005_a6", HERE / "method.py")
method = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(method)


def fixture():
    seeds = ["a_right", "a_left"] + [f"d{i}_center" for i in range(8)]
    edges = ["a_left", "a_right"]
    near = dict.fromkeys(edges, edges)
    raw = dict.fromkeys(edges, 0.5)
    for i, c in enumerate(seeds[2:]):
        other = f"d{i}_extra"
        near[c] = [c, other]
        raw[c] = 0.4
        raw[other] = 0.375
    return dict(seeds=seeds, raw=raw, near=near)


def test_contract_and_gap():
    x = fixture()
    for name, value in json.loads((HERE / "config.json").read_bytes())["policy"].items():
        assert getattr(method, name) == value
    # Directly represent the threshold without a rounded difference.
    a, b = x["seeds"][:2]
    x["raw"].update({a: 0.025, b: 0.0})
    assert len(method.plan(x)) == 14
    x["raw"][a] = 0.02500001
    assert method.plan(x) == []


def test_k_and_rank_ties_use_corpus_order():
    x = fixture()
    original = copy.deepcopy(x)
    k = method.plan(x)
    assert k == x["seeds"] + [f"d{i}_extra" for i in range(4)]
    ranked = method.rank(x, {c: 0.0 for c in reversed(k)})
    assert ranked[:2] == ["a_left", "a_right"]
    assert ranked[2:] == x["seeds"][2:]
    assert len(set(ranked)) == 10 and x == original


def test_closed_zero_context_cutoff_and_forced_seeds():
    x = fixture()
    raw = x["raw"]
    raw["a_right"] = 0.7
    raw["a_left"] = 0.6
    raw["d0_center"] = 0.59
    raw["d0_extra"] = raw[x["seeds"][9]] - 0.03
    raw["d1_center"] = 0.58
    raw["d1_extra"] = raw["d0_extra"] - 0.00001
    assert method.plan(x) == []
    result = method.rank(x, {})
    assert "d0_extra" in result and "d1_extra" not in result
    assert len(set(result)) == 10
    # A synthetic inversion under the cutoff still retains a seed in M.
    raw["a_left"] = 0.35
    assert "a_left" in method.rank(x, {})


def test_inversion_uses_max_for_gain_and_first_seed_for_h():
    x = fixture()
    x["raw"]["a_left"] = 0.51
    assert method._gains(x)["a"] == 0.51 - 0.4
    local = dict.fromkeys(method.plan(x), 0.0)
    # d0 is at 1.38 with the H bonus. The a document is at 1.35 without it.
    local["d0_center"] = 0.52
    assert method.rank(x, local)[:3] == ["d0_center", "a_left", "a_right"]


def test_head_promotion_uses_any_confirmed_seed_and_preserves_slots():
    x = fixture()
    local = dict.fromkeys(method.plan(x), 0.0)
    local["a_right"] = 0.07
    local["d0_center"] = 0.48
    # H has right, d0, left. Both adjustments together allow left to win.
    assert method.rank(x, local)[:3] == ["a_left", "d0_center", "a_right"]


def test_both_corrections_use_original_f_only_and_no_id_decoding():
    group = ["doc_first", "doc_next", "doc_last"]
    near = {"doc_first": group[:2], "doc_last": group[1:]}
    scores = dict(zip(group, [1.0, 1.01, 1.02]))
    # Last has best unmodified F among non-first chunks, so first gets no boost.
    assert method._adjusted(group, near, scores) == [group[1], group[0], group[2]]
    # Neither neighbor carries its own seed evidence.
    assert method._adjusted(group, {group[1]: group}, scores) == group[::-1]
    scores[group[2]] = 1.01
    assert method._adjusted(group, near, scores) == group


def test_missing_context_is_an_error_and_fewer_than_four_extras_work():
    x = fixture()
    with pytest.raises(KeyError):
        method.rank(x, {})
    x["raw"] = {c: score for c, score in x["raw"].items() if c in x["seeds"]}
    x["near"] = {s: [c for c in ns if c in x["raw"]] for s, ns in x["near"].items()}
    assert method.plan(x) == x["seeds"]
    assert len(set(method.rank(x, dict.fromkeys(x["seeds"], 0.1)))) == 10
