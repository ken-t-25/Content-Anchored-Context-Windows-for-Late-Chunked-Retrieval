import math
from copy import deepcopy

import numpy as np
import pytest

import fit
import method as m


def example():
    seeds = [f"src_A_{i}" for i in range(2)] + [f"src_{i}_0" for i in range(8)]
    raw = {s: .8 - .01 * i for i, s in enumerate(seeds)}
    raw.update({"src_5_1": .70, "src_4_1": .70, "src_3_1": .70,
                "src_2_1": .70, "src_A_2": .68, "src_5_2": .70})
    return {"seeds": seeds, "raw": raw}


def test_plan_and_scoring():
    x = example()
    k = m.plan(x)
    assert k == x["seeds"] + ["src_A_2", "src_2_1", "src_3_1", "src_4_1"]
    local = {c: .6 + .01 * i for i, c in enumerate(k)}
    original = deepcopy((x, local))
    f, top, z = m.features(x, local)
    w = m.weights()
    rewards = m.rewards(x, local)
    assert rewards.keys() == {m.doc(c) for c in k}
    assert all(math.isfinite(b) for b in rewards.values())
    for c in k:
        d = m.doc(c)
        logit = w[0] * (f[c] - top[d]) / m.UNIT + np.dot(w[1:], z[d])
        assert f[c] + rewards[d] == pytest.approx(logit * m.UNIT / w[0])
    rank = m.rank(x, local)
    assert len(set(rank)) == 10 and set(rank) <= set(k)
    assert rank == sorted(k, key=lambda c: f[c] + rewards[m.doc(c)], reverse=True)[:10]
    assert (x, local) == original


def test_single_source_ties_and_short_pool():
    raw = {f"part_1_{i}": .3 for i in range(12)}
    x = {"seeds": list(raw)[::-1][:10], "raw": raw}
    assert m.plan(x) == x["seeds"] + list(raw)[:2]
    local = {c: .1 for c in m.plan(x)}
    assert m.rank(x, local) == list(raw)[:10]
    assert m.rewards(x, local).keys() == {"part_1"}


def test_plan_ties_use_corpus_order():
    seeds = [f"s{i}_0" for i in range(10)]
    extra = [f"s{i}_1" for i in (7, 9, 5, 1, 0, 3)]
    x = {"seeds": seeds, "raw": dict.fromkeys(extra + seeds, .5)}
    assert m.plan(x) == seeds + extra[:4]


def test_split_by_source():
    sources = [str(i) for i in range(20)] + ["2", "9"]
    folds = fit.partition(sources)
    assert folds[2] == folds[-2] and folds[9] == folds[-1]
    assert np.array_equal(folds, fit.partition(sources[::-1])[::-1])
    assert np.bincount(folds[:20]).tolist() == [4] * 5


def test_fit_padding_and_gradient():
    # Two valid alternatives with opposite labels, one absent alternative.
    design = np.zeros((2, 3, len(fit.PRIOR)))
    design[:, 2, :] = np.nan
    design[:, 1, 0] = 1.
    w = fit.fit(design, np.array([0, 1]))
    gradient = fit.RIDGE * (w[0] - 1) + 2 / (1 + math.exp(-w[0])) - 1
    assert abs(gradient) < 2e-8
    assert np.array_equal(w[1:], fit.PRIOR[1:])
    with pytest.raises(ValueError):
        m.offsets({}, {}, (-1., *w[1:]))
