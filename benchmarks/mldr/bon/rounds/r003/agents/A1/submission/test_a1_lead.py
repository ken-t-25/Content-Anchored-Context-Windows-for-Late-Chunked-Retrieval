"""Synthetic checks, without panel or evaluator imports."""
from copy import deepcopy
import importlib.util
from math import isfinite
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("r003_A1_method", Path(__file__).with_name("method.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def fixture():
    seeds = ["a_b_1", "a_b_3", "d_1", *(f"tail{i}_2" for i in range(7))]
    near = {s: [s] for s in seeds}
    near["a_b_1"] += ["a_b_2", "a_b_0"]
    near["a_b_3"] += ["a_b_2", "a_b_4"]
    near["d_1"] += ["d_0", "d_2"]
    near["tail0_2"] += ["tail0_1"]
    raw = dict.fromkeys(["tail0_1", "d_2", "d_0", "a_b_4", "a_b_0", "a_b_2"], 0.3)
    raw.update(dict.fromkeys(reversed(seeds), 0.5))
    raw.update(a_b_1=0.9, a_b_3=0.89, d_1=0.8)
    return dict(seeds=seeds, near=near, raw=raw)


def test_plan_unique_stable_and_one_step():
    x = fixture()
    assert m.doc("a_b_3") == "a_b"
    assert m.plan(x) == x["seeds"] + ["a_b_4", "a_b_0", "a_b_2", "d_2"]
    x["raw"]["tail0_1"] = 0.499
    x["raw"]["d_1"] = 0.55
    assert m.plan(x)[-1] == "tail0_1"


def test_one_source_and_fewer_than_four_extras():
    seeds = [f"a_b_{i}" for i in range(10)]
    x = dict(seeds=seeds, near={s: [s] for s in seeds}, raw=dict.fromkeys(seeds, 0.6))
    x["raw"][seeds[0]] = 0.7
    local = dict.fromkeys(seeds, 0.4)
    assert m.plan(x) == seeds
    assert m.rewards(x, local) == {"a_b": 0.0}
    assert m.rank(x, local) == seeds


def test_corpus_ties_independent_of_request_order():
    x = fixture()
    x["raw"] = dict.fromkeys(x["raw"], 0.6)
    local = dict.fromkeys(reversed(m.plan(x)), 0.7)
    assert all(v == 0.0 for v in m.rewards(x, local).values())
    assert m.rank(x, local) == [c for c in x["raw"] if c in local][:10]
    del local[m.plan(x)[0]]
    with pytest.raises(KeyError):
        m.rank(x, local)


def test_rank_cost_boundary_and_purity():
    x = fixture()
    local = {s: i * 0.04 for i, s in enumerate(m.plan(x))}
    original = deepcopy((x, local))
    bonus = m.rewards(x, local)
    assert set(bonus) == {m.doc(s) for s in local}
    assert all(isfinite(v) for v in bonus.values())
    def score(s):
        return 2 * x["raw"][s] + local[s] + bonus[m.doc(s)]
    expected = sorted((c for c in x["raw"] if c in local), key=score, reverse=True)
    assert m.rank(x, local) == expected[:10]
    assert len(set(m.rank(x, local))) == 10
    assert original == (x, local)
    assert m.rewards(x, dict.fromkeys(local, 0.0)) == bonus



def test_distinct_source_margin_ignores_repeated_leader():
    x = fixture()
    bonus = m.rewards(x, {})
    assert bonus["a_b"] == pytest.approx(3 * (0.9 - 0.8))
    assert all(v == 0.0 for k, v in bonus.items() if k != "a_b")
    x["raw"]["a_b_3"] = 0.9
    assert m.rewards(x, {}) == bonus


@pytest.mark.parametrize("gap", [0, 1e-10])
def test_tied_or_near_tied_sources(gap):
    x = fixture()
    x["raw"]["a_b_3"] = x["raw"]["d_1"] = 0.9 - gap
    bonus = m.rewards(x, {})
    assert bonus["a_b"] == pytest.approx(3 * gap, abs=1e-15)
    assert bonus["d"] == 0.0
