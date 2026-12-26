"""Self-contained synthetic boundary and request tests for A4."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("a4_method", Path(__file__).with_name("method.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def sample():
    # a_0 and a_2 share a_1. b_9 touches b_10 across a digit boundary.
    seeds = ["a_0", "b_10", "a_2", "b_9", "a_6"] + [f"c{i}_1" for i in range(5)]
    near = {c: [c] for c in seeds}
    near.update(a_0=["a_0", "a_1"], a_2=["a_1", "a_2", "a_3"],
                b_9=["b_8", "b_9", "b_10"], b_10=["b_9", "b_10"],
                a_6=["a_5", "a_6"])
    raw = {c: 0.5 for c in sorted({c for group in near.values() for c in group})}
    for i, c in enumerate(seeds):
        raw[c] = 0.9 - i * 0.03
    x = dict(seeds=seeds, near=near, raw=raw)
    return x, raw.copy()


def test_first_last_shared_neighbor_and_direction():
    x, local = sample()
    ev = m.evidence(x, local)
    assert ev["a_0"][3:] == (0, 0)
    assert ev["a_1"][3:] == pytest.approx((0.81, 0.63))
    assert ev["b_10"][3:] == pytest.approx((0.54, 0))
    assert ev["b_9"][3:] == pytest.approx((0, 0.72))
    assert ev["a_6"][1:] == pytest.approx((0.81, 0.63, 0, 0))
    assert ev["b_8"][1:3] == pytest.approx((0.72, 0.54))
    assert ev["c4_1"][1:] == (0, 0, 0, 0)


def test_cross_document_rejected():
    x, local = sample()
    x["near"]["a_6"].append("b_8")
    with pytest.raises(ValueError, match="Cross-document"):
        m.rank(x, local)


def test_requests_unique_missing_scores_fail_and_input_unchanged():
    x, local = sample()
    before = deepcopy((x, local))
    requested = m.plan(x)
    assert requested == list(x["raw"])
    assert requested.count("a_1") == 1
    top = m.rank(x, local)
    assert len(top) == len(set(top)) == 10 and set(top) <= set(requested)
    assert m.rank(x, local) == top and (x, local) == before
    del local["a_1"]
    with pytest.raises(KeyError):
        m.rank(x, local)


def test_ties_keep_corpus_order_and_zero_weights_equal_cos10():
    x, local = sample()
    base = sorted(x["raw"], key=lambda c: 2*x["raw"][c] + local[c], reverse=True)
    assert m.order(m.evidence(x, local), (0, 0, 0, 0)) == base[:10]
    x["raw"] = dict.fromkeys(x["raw"], 0.5)
    assert m.rank(x, x["raw"]) == list(x["raw"])[:10]
