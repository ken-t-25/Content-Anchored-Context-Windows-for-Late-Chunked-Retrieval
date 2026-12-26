"""Synthetic tests. No labels from any evaluation panel are needed."""
from copy import deepcopy
import hashlib

import numpy as np
import pytest

import fit
import method


def sample():
    chunks = [f"a_b_{i}" for i in range(15)]
    idx = [11, 9, 7, 5, 3, 1, 13, 0, 6, 14]
    seeds = [chunks[i] for i in idx]
    near = {chunks[i]: chunks[max(0, i-1):i+2] for i in idx}
    return dict(raw=dict.fromkeys(chunks, .5), seeds=seeds, near=near)


def test_seed_order_and_ties(monkeypatch):
    x = sample()
    k = method.plan(x)
    assert k == x["seeds"] + ["a_b_2", "a_b_4", "a_b_8", "a_b_10"]
    local = dict.fromkeys(reversed(k), .2)
    before = deepcopy((x, local))
    monkeypatch.setattr(method, "_weights", lambda: (2., 1.))
    order = method.order(x, local)
    assert order == [c for c in x["raw"] if c in local]
    assert method.rank(x, local) == order[:10]
    assert (x, local) == before
    with pytest.raises(ValueError):
        method.rank(x, {**local, "a_b_12": 1.})
    del local[k[0]]
    with pytest.raises(ValueError):
        method.rank(x, local)


def test_h_uses_max_for_gap_but_first_seed_for_bonus():
    x = dict(seeds=["A_1", "A_0", "B_0"], raw={"A_0": .75, "A_1": .625, "B_0": .5},
             near={"A_1": ["A_0", "A_1"], "A_0": ["A_0", "A_1"], "B_0": ["B_0"]})
    assert method._gaps(x) == {"A": .25, "B": 0}
    local = {"A_0": -1.25, "A_1": -.99, "B_0": 0.}
    assert method.h_order(x, local) == ["B_0", "A_1", "A_0"]


def test_refill_preserves_every_slot_and_can_change_membership():
    x = sample()
    local = dict.fromkeys(method.plan(x), 0.)
    local["a_b_14"] = 1.
    h = method.h_order(x, local)
    assert h[0] == "a_b_14"
    assert "a_b_14" not in method.refill(x, local, h, (1., 0.))[:10]
    x = {"raw": {"A_1": .4, "A_2": .6, "Z_0": .1}}
    local = {"Z_0": .4, "A_2": .35, "A_1": .6}
    slots = ["A_2", "Z_0", "A_1"]
    assert method.refill(x, local, slots, (1., 1.)) == ["A_1", "Z_0", "A_2"]
    assert method.refill(x, local, slots, (2., 1.)) == slots


def test_split_by_source_with_duplicates():
    sources = [str(i) for i in range(11)]
    rows = [{"source": s} for s in sources + ["3", "3", "8"]]
    expected = sorted(sources, key=lambda s: hashlib.sha256(("r004/A4/0/" + s).encode()).hexdigest())
    assert fit.split(rows[::-1]) == {s: i % 5 for i, s in enumerate(expected)}


def test_example_restricts_to_requested_positive_siblings():
    x = sample()
    x["raw"]["other_0"] = .5
    x["seeds"][-1] = "other_0"
    x["near"]["other_0"] = ["other_0"]
    row = dict(x=x, local=dict.fromkeys(method.plan(x), .75), gold="other_0", source="other")
    assert fit.example(row) is None
    row.update(gold="a_b_12", source="a_b")
    assert fit.example(row) is None
    row["gold"] = "a_b_9"
    xg, positive = fit.example(row)
    assert xg.shape == (13, 2)
    assert positive == 1
    np.testing.assert_allclose(xg, [[.5, .75]] * 13)


def groups():
    return [(np.array([[0., 0.], [2., 4.]]), 1),
            (np.array([[1., 6.], [4., 5.], [7., 7.]]), 0)]


def test_center_then_rms_per_chunk_and_loss_per_query():
    rms, data = fit.design(groups())
    np.testing.assert_allclose(rms, np.sqrt([20 / 5, 10 / 5]))
    np.testing.assert_allclose(data[0][:2].mean(axis=0), [0, 0])
    np.testing.assert_allclose(data[0][2:].mean(axis=0), [0, 0])
    assert fit.objective(np.zeros(2), data)[0] == pytest.approx(np.log(6) / 2)
    b = np.array([.7, -.8])
    z = data[0] @ b
    loss = (np.log(sum(np.exp(z[:2]))) - z[1] + np.log(sum(np.exp(z[2:]))) - z[2]) / 2
    assert fit.objective(b, data)[0] == pytest.approx(loss + .005 * (b @ b))


def test_derivatives_and_convergence():
    _, data = fit.design(groups())
    b = np.array([.1, -.3])
    _, grad, hess = fit.objective(b, data)
    eps = 1e-5
    for i, shift in enumerate(np.eye(2) * eps):
        u, v = fit.objective(b + shift, data), fit.objective(b - shift, data)
        assert grad[i] == pytest.approx((u[0] - v[0]) / (2 * eps), abs=1e-8)
        np.testing.assert_allclose(hess[:, i], (u[1] - v[1]) / (2 * eps), atol=1e-8)
    model = fit.optimize(groups())
    assert model["grad_norm"] <= 1e-8
    np.testing.assert_allclose(np.array(model["weights"]) * model["rms"], model["standardized"])


def test_heldout_contents_never_enter_fit():
    x = sample()
    x["raw"]["a_b_11"] = .7
    local = dict.fromkeys(method.plan(x), .3)
    local["a_b_9"] = .5
    rows = [dict(x=x, local=local, qid="train", source="a_b", gold="a_b_9"),
            dict(qid="unread", source="held")]
    result = fit.fit_split(rows, {"a_b": 1, "held": 0}, 0)
    assert result["fit_qids"] == result["train_qids"] == ["train"]
    assert result["heldout_qids"] == result["scored_qids"] == ["unread"]
    assert result["chunks"] == len(local)
