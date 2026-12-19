"""Offline synthetic contract tests for r002 A4."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

spec = spec_from_file_location("r002_a4", Path(__file__).with_name("method.py"))
method = module_from_spec(spec)
spec.loader.exec_module(method)


def fixture(extras):
    seeds = [f"doc_{i}_0" for i in range(10)]
    raw = {f"doc_{i}_1": .25 for i in range(extras)}
    raw.update({c: .5 for c in reversed(seeds)})
    return dict(raw=raw, seeds=seeds)


@pytest.mark.parametrize("n", [0, 1, 3, 4, 5, 10])
def test_budget_unique_and_ties(n):
    x = fixture(n)
    used = method.plan(x)
    assert used == x["seeds"] + list(x["raw"])[:min(n, 4)]
    assert len(used) == len(set(used)) == 10 + min(n, 4)
    local = {c: 1 - 2*x["raw"][c] for c in reversed(used)}
    assert method.rank(x, local) == [c for c in x["raw"] if c in used][:10]


def test_use_strongest_seed_even_if_far_and_only_score_requests():
    x = fixture(6)
    raw = x["raw"]
    raw["doc_5_0"] = .5
    raw["doc_5_9"] = .875
    x["seeds"] = ["doc_5_9"] + x["seeds"][:-1]
    del raw["doc_9_0"]
    raw["doc_5_1"] = .125
    used = method.plan(x)
    assert used[10:] == ["doc_5_1", "doc_0_1", "doc_1_1", "doc_2_1"]
    local = dict.fromkeys(used, 0.)
    local["doc_5_1"] = .25
    ranked = method.rank(x, local)
    assert ranked[:3] == ["doc_5_9", "doc_5_0", "doc_5_1"]
    assert len(set(ranked)) == 10 and set(ranked) <= set(used)


def test_actual_fusion_replaces_proxy():
    x = fixture(5)
    x["raw"]["doc_0_0"] = .625
    used = method.plan(x)
    local = dict.fromkeys(used, 0.)
    local["doc_1_1"] = 1.
    local["doc_0_1"] = .25
    top = method.rank(x, local)
    assert top[:3] == ["doc_0_0", "doc_1_1", "doc_0_1"]
    assert method.plan(x) == used
