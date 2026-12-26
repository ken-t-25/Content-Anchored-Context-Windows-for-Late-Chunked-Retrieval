from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("a5_candidate", Path(__file__).with_name("method.py"))
method = importlib.util.module_from_spec(spec)
spec.loader.exec_module(method)


def sample():
    seeds = list("abcdefghij")
    raw = {"k": .49, "l": .47, "m": .46, **{c: .5 for c in seeds}}
    near = {c: [c] for c in seeds}
    near.update(a=["a", "m"], j=["k", "j", "l"])
    return {"text": "opaque", "raw": raw, "seeds": seeds, "near": near,
            "tokens": dict.fromkeys(raw, 512)}


def test_plan_includes_margin_and_tail_neighbors():
    x = sample()
    before = deepcopy(x)
    assert method.plan(x) == list("klabcdefghij")
    assert x == before


def test_scores_only_and_stable_ties():
    x = sample()
    before = deepcopy(x)
    local = dict.fromkeys(reversed(method.plan(x)), .45)
    local.update(k=.87, l=.43)
    assert method.rank(x, local) == list("kabcdefghi")
    assert x == before
    assert len(local) == 12


@pytest.mark.parametrize("change", ["extra", "missing"])
def test_no_unbilled_or_missing_scores(change):
    x = sample()
    local = dict.fromkeys(method.plan(x), .4)
    if change == "extra":
        local["m"] = .99
    else:
        del local["j"]
    with pytest.raises(ValueError):
        method.rank(x, local)


@pytest.mark.parametrize("score, count", [(.1, 10), (.499, 13)])
def test_extremes_and_small_budgets(score, count):
    x = sample()
    x["raw"].update(dict.fromkeys("klm", score))
    assert len(method.plan(x)) == count
    for n in (3, 6, 10):
        request = method.allocate(x, .03, n)
        local = dict.fromkeys(request, .45)
        ranked = method.fuse(x, local, n)
        assert len(set(ranked)) == len(ranked) == 10
        assert set(ranked) <= set(x["seeds"]) | set(request)
        assert len(set(request)) == len(request) == n + count - 10
