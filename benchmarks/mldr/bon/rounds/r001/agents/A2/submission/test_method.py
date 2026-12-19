"""Synthetic tests. No corpus, labels or network are needed to run them."""

from copy import deepcopy
import math

import pytest
import method
import fit


def toy(suffix="", shift=0):
    ids = [f"item-{i}{suffix}" for i in range(12)]
    seeds = ids[1:11]
    raw = {c: 0.9 - (i + shift) / 200 if c in seeds else 0.83 for i, c in enumerate(ids)}
    local = {c: 0.84 + (i + shift) / 200 for i, c in enumerate(ids)}
    near = {c: ids[i:i+3] for i, c in enumerate(seeds)}
    x = dict(text="Which example?", seeds=seeds, raw=raw, near=near,
             tokens={c: 320 + i for i, c in enumerate(ids)})
    return x, local


def test_full_budget_determinism_and_unique_output():
    x, local = toy()
    before = deepcopy((x, local))
    request = method.plan(x)
    assert request == list(x["raw"])
    assert set(request) == set().union(*x["near"].values())
    actual = method.rank(x, {c: local[c] for c in reversed(request)})
    assert actual == method.rank(x, local)
    assert len(actual) == len(set(actual)) == 10
    assert set(actual) <= set(request)
    assert (x, local) == before


def test_identifier_renaming_is_invisible():
    x, local = toy()
    y, other = toy("_unrelated")
    assert method.features(x, local) == method.features(y, other)
    assert [s + "_unrelated" for s in method.rank(x, local)] == method.rank(y, other)


def test_stable_ties_and_projection():
    x, local = toy()
    x["raw"] = {i: 0.5 for i in x["raw"]}
    local = {i: 0.5 for i in local}
    assert method.rank(x, local) == list(x["raw"])[:10]
    for value, expected in ((-10, 0), (10, 1)):
        model = dict(mean=[0], scale=[1], coef=[0], intercept=value)
        assert method.weight([1], model) == expected


@pytest.mark.parametrize("bad", ["missing", "extra", "nonfinite"])
def test_incomplete_input_rejected(bad):
    x, local = toy()
    if bad == "missing":
        local.pop(next(iter(local)))
    elif bad == "extra":
        local["unexpected"] = 0.5
    else:
        local[next(iter(local))] = math.nan
    with pytest.raises(ValueError):
        method.rank(x, local)


def test_source_grouping_and_training_only_scaler():
    rows = []
    for i in range(24):
        x, local = toy(shift=i)
        rows.append(dict(x=x, local=local, source=str(i // 2), qid=i, gold=x["seeds"][i % 10]))
    assert all(fit.fold(r["source"]) == fit.fold(rows[j ^ 1]["source"]) for j,r in enumerate(rows))
    held = fit.fold("0")
    train = [r for r in rows if fit.fold(r["source"]) != held]
    assert train and len(train) < len(rows)
    model = fit.fit(train, *fit.SETTINGS[fit.MAIN])
    expected = sum(r["x"]["raw"][r["x"]["seeds"][0]] for r in train) / len(train)
    assert model["mean"][method.FEATURES.index("raw_max")] == pytest.approx(expected)
    assert len(model["coef"]) == len(method.FEATURES) == 18
