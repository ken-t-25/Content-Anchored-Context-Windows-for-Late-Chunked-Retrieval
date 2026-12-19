"""Synthetic contract tests. No access to scores, labels, or IDs from a panel."""
import copy
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("a2_method", Path(__file__).with_name("method.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def fixture(a=0.90, b=0.88, rise=0.05, other=0.899):
    u, v = "long_doc_0", "long_doc_1"
    raw = {u: a, v: b, "interleaved_0": other, **{f"x{i}_0": 0.1 for i in range(7)}}
    seeds = sorted(raw, key=raw.get, reverse=True)
    near = {c: [c] for c in seeds}
    near[u] = near[v] = [u, v]
    x = dict(raw=raw, seeds=seeds, near=near)
    return x, {**raw, v: b + rise}, u, v


def test_full_h_projection_despite_intervening_other_source():
    x, local, u, v = fixture()
    before = copy.deepcopy((x, local))
    h, _ = m.layout(x, local)
    assert h[:3] == [u, "interleaved_0", v]
    out = m.order(x, local)
    assert out[:3] == [v, "interleaved_0", u]
    assert list(map(m.doc, out)) == list(map(m.doc, h))
    assert out == m.rank(x, local)
    assert (x, local) == before


def test_extra_can_replace_seed_at_cutoff():
    raw = {f"x{i}_0": 0.9 for i in range(9)}
    raw.update({"a_0": 0.50, "a_1": 0.48})
    seeds = list(raw)[:10]
    near = {c: [c] for c in seeds}
    near["a_0"] = ["a_0", "a_1"]
    x = dict(raw=raw, seeds=seeds, near=near)
    local = {**raw, "a_1": 0.53}
    assert m.layout(x, local)[0] == list(raw)
    assert m.order(x, local)[9:] == ["a_1", "a_0"]
    assert m.rank(x, local)[-1] == "a_1"
    assert set(m.order(x, local)) == set(m.plan(x))


def test_true_peak_original_disorder_and_document_lead():
    x, _, u, v = fixture(a=0.88, b=0.90)
    x["seeds"].remove(u)
    x["seeds"].insert(0, u)
    gain, lead = m.priors(x)
    assert gain[m.doc(u)] == pytest.approx(0.80)
    assert lead[m.doc(v)] == 0.06
    assert m.plan(x)[:2] == [u, v]
    x["seeds"][:2] = [v, u]
    assert m.priors(x)[1][m.doc(v)] == 0.0


def test_limit_four_corpus_tie_no_unrequested_local():
    raw = {f"x{i}_{j}": (0.50 if j == 0 else 0.25) for i in range(10) for j in (0, 1)}
    seeds = list(raw)[::2][::-1]
    near = {f"x{i}_0": [f"x{i}_0", f"x{i}_1"] for i in range(10)}
    x = dict(raw=raw, seeds=seeds, near=near)
    k = m.plan(x)
    assert k == seeds + [f"x{i}_1" for i in range(4)]
    local = {c: raw[c] for c in k}
    assert m.order(x, local) == list(raw)[::2] + k[10:]
    with pytest.raises(ValueError):
        m.order(x, {**local, "x9_1": 0.99})
    local.pop("x1_0")
    with pytest.raises(ValueError):
        m.order(x, local)


def test_inferred_pair_only_in_ablation():
    raw = {f"doc_{i}": 0.5 for i in range(4)}
    x = dict(raw=raw, near={"doc_0": ["doc_0", "doc_1"], "doc_3": ["doc_2", "doc_3"]})
    assert m.edges(x, raw)["doc_1"] == ["doc_0"]
    assert m.edges(x, raw, "complete")["doc_1"] == ["doc_0", "doc_2"]


def test_score_tie_follows_corpus_even_with_reversed_local_keys():
    x, local, u, v = fixture(0.5, 0.4375, 0.125, 0.2)
    h, fusion = m.layout(x, local)
    scores = m.adjusted(x, local, fusion, m.edges(x, local), 0, -1)
    assert scores[u] == scores[v]
    assert m.order(x, dict(reversed(list(local.items())))) == h
    assert m.refill([v, u], {u: 1, v: 1}) == [u, v]


def test_no_positive_change_preserves_h_even_if_adjusted_crosses():
    x, local, u, v = fixture(a=0.50, b=0.48, rise=0)
    local[u] = 0.45
    h, fusion = m.layout(x, local)
    scores = m.adjusted(x, local, fusion, m.edges(x, local), 0, -1)
    assert scores[v] > scores[u]
    assert m.order(x, local) == h


def test_nonadjacent_competitors_cannot_swap():
    x, local, u, v = fixture()
    w = "long_doc_2"
    x["raw"][w] = 0.88
    x["raw"][v] = 0.1
    x["seeds"][x["seeds"].index(v)] = w
    del x["near"][v]
    x["near"][w] = [v, w]
    local.update({v: 0.2, w: 0.93})
    assert m.order(x, local) == m.layout(x, local)[0]
    assert w not in m.edges(x, local)[u]

