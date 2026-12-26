"""Synthetic checks only. No panel access."""
import copy
import math

import pytest

import method


def sample():
    seeds = ["lead_d_0", "lead_d_1", "end_2", "alone_0"] + [f"m{i}_1" for i in range(6)]
    near = {
        "lead_d_0": ["lead_d_0", "lead_d_1"],
        "lead_d_1": ["lead_d_0", "lead_d_1", "lead_d_2"],
        "end_2": ["end_1", "end_2"],
        "alone_0": ["alone_0"],
        **{f"m{i}_1": [f"m{i}_{j}" for j in range(3)] for i in range(6)},
    }
    raw = {c: .5 for group in near.values() for c in group}
    return dict(seeds=seeds, near=near, raw=raw)


def test_k_and_corpus_ties():
    x = sample()
    before = copy.deepcopy(x)
    expected = x["seeds"] + ["lead_d_2", "end_1", "m0_0", "m0_2"]
    assert method.plan(x) == expected
    local = dict.fromkeys(reversed(expected), .5)
    result = method.rank(x, local)
    assert result == ["lead_d_0", "lead_d_1", "lead_d_2", "alone_0",
                      "end_1", "end_2", "m0_0", "m0_1", "m0_2", "m1_1"]
    assert x == before


def test_true_max_for_k_first_ranked_seed_for_position():
    x = sample()
    x["raw"].update(lead_d_1=.5000001, m1_2=.50000005)
    g = .5000001 - .5
    assert method.gains(x)["lead_d"] == g
    assert method.plan(x)[10:12] == ["lead_d_2", "m1_2"]
    values = method.rewards(x, {})
    assert values["lead_d"] == 3 * g + .06
    assert values["alone"] == .06 and values["end"] == 0.0
    assert all(math.isfinite(v) for v in values.values())
    x["seeds"][:2] = reversed(x["seeds"][:2])
    assert method.rewards(x, {})["lead_d"] == 3 * g


def test_same_doc_order_and_request_boundary():
    x = sample()
    requested = method.plan(x)
    local = dict.fromkeys(requested, .5)
    local["lead_d_1"] = .51
    assert method.rank(x, local)[:3] == ["lead_d_1", "lead_d_0", "lead_d_2"]
    with pytest.raises(ValueError):
        method.rank(x, {**local, "m5_2": 1.0})
    local.pop("m0_0")
    with pytest.raises(ValueError):
        method.rank(x, local)


def test_single_source_with_no_extras():
    seeds = [f"one_{i}" for i in range(10)]
    x = dict(seeds=seeds, raw=dict.fromkeys(seeds, .6),
             near={s: seeds[max(i-1, 0):i+2] for i, s in enumerate(seeds)})
    assert method.plan(x) == seeds
    local = {s: .1 * i for i, s in enumerate(seeds)}
    assert method.rank(x, local) == seeds[::-1]
