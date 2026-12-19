from copy import deepcopy
import pytest

from method import SLOPE, plan, rank


def sample():
    seeds = list("abcdefghij")
    near = {c: [c] for c in seeds}
    near["a"] += ["b", "k"]
    near["b"] += ["k"]
    near["d"] += ["l"]
    raw = dict.fromkeys("lkabcdefghij", .75)
    return dict(text="", seeds=seeds, near=near, raw=raw,
                tokens=dict.fromkeys(raw, 512))


def test_exact_requests_and_corpus_ties():
    x = sample()
    before = deepcopy(x)
    requested = plan(x)
    assert requested == list("kabcdefghij")
    local = dict.fromkeys(reversed(requested), .75)
    assert rank(x, local) == list("kabcdefghi")
    assert x == before


def test_length_prior_and_score_dominance():
    x = sample()
    local = dict.fromkeys(plan(x), .75)
    x["tokens"]["j"] = 1024 if SLOPE > 0 else 256
    ranking = rank(x, local)
    assert ranking[0] == "j" and len(set(ranking)) == len(ranking) == 10
    local["j"] -= .25
    assert "j" not in rank(x, local)


def test_ignore_unrequested_and_fail_on_missing():
    x = sample()
    local = dict.fromkeys(plan(x), .75)
    local["l"] = 1
    assert "l" not in rank(x, local)
    del local["k"]
    with pytest.raises(KeyError):
        rank(x, local)
