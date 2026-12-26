"""Synthetic checks. No panel or model access."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("r004_a1", Path(__file__).with_name("method.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def make_panel():
    # A document name may itself contain underscores. The first seed of
    # doc_a is internal and the second seed is slightly stronger.
    seeds = ["doc_a_1", "doc_a_0"] + [f"b{i}_0" for i in range(8)]
    raw = {"doc_a_0": 0.500001, "doc_a_1": 0.5, "doc_a_2": 0.1}
    near = {"doc_a_1": list(raw), "doc_a_0": ["doc_a_0", "doc_a_1"]}
    for i in range(8):
        seed, other = f"b{i}_0", f"b{i}_1"
        raw[seed] = 0.25
        raw[other] = 0.1
        near[seed] = [seed, other]
    x = dict(raw=raw, seeds=seeds, near=near)
    return x, dict.fromkeys(reversed(m.plan(x)), 0.25)


def test_k_and_bonus():
    x, local = make_panel()
    expected = x["seeds"] + ["doc_a_2", "b0_1", "b1_1", "b2_1"]
    assert m.plan(x) == expected
    gap, lead = m._bonuses(x)
    assert gap["doc_a"] == 0.500001 - 0.25
    assert lead["doc_a"] == 0 and lead["b1"] == 0.06
    assert m.arrange(x, local, "H")[:3] == ["doc_a_0", "doc_a_1", "doc_a_2"]
    # D+g must include the actual maximum even across a small inversion.
    x["raw"]["b3_1"] = 0.3500005
    assert m.plan(x)[10:12] == ["doc_a_2", "b3_1"]
    assert m.plan(x)[:10] == x["seeds"]


def test_unrequested_and_ties():
    x, local = make_panel()
    x["raw"]["doc_a_0"] = x["raw"]["doc_a_1"]
    local["doc_a_1"] = 0.75
    assert m.arrange(x, local, "D")[0] == "doc_a_0"
    assert m.arrange(x, local, "L")[0] == "doc_a_1"
    local["doc_a_1"] = 0.25
    for rule in ("H", "D", "L", *m.FIXED, *m.ADAPTIVE):
        assert m.arrange(x, local, rule)[:2] == ["doc_a_0", "doc_a_1"]
    del local["doc_a_1"]
    with pytest.raises(KeyError):
        m.order(x, local)


def test_refill_full_k_and_cutoff():
    seeds = [f"s{i}_0" for i in range(9)] + ["a_0"]
    raw = dict.fromkeys(seeds[:9], 0.8)
    raw.update(a_0=0.20, a_1=0.19)
    near = {c: [c] for c in seeds}
    near["a_0"].append("a_1")
    x = dict(seeds=seeds, raw=raw, near=near)
    local = dict(raw, a_0=0.25, a_1=0.269)
    h = m.arrange(x, local, "H")
    assert h == seeds + ["a_1"]
    assert m.arrange(x, local, "D_close")[9:] == ["a_1", "a_0"]
    for rule in ("H", "D", "L", *m.FIXED, *m.ADAPTIVE):
        full = m.arrange(x, local, rule)
        assert sorted(full) == sorted(raw)
        assert full[:9] == seeds[:9]
        assert list(map(m.document, full)) == list(map(m.document, h))
    assert m.order(x, local) == m.arrange(x, local, m.SELECTED)
    assert m.rank(x, local) == m.order(x, local)[:10]


def test_profile_and_mixture():
    ids = ["u_0", "u_1", "u_2"]
    d = dict(zip(ids, (0.8, 0.8 - 1e-12, 0.4)))
    local = dict(zip(ids, (-1.0, 1.0, -1.0)))
    assert m._profile(ids[:1], local) == (0, 0)
    assert m._profile(ids, dict.fromkeys(ids, 0.5)) == (0, 0)
    for signal in ("D", "L"):
        close, clear = signal + "_close", signal + "_clear"
        pivot = dict(zip(ids, (0.03, 0.0, 0.0)))
        assert m.weight(close, ids, pivot, pivot) == pytest.approx(0.5)
        assert m.weight(clear, ids, pivot, pivot) == pytest.approx(0.5)
        assert m.weight(close, ids, d, d) > 0.99
        assert m.weight(clear, ids, d, d) < 0.26
        assert m.weight(close, ids, local, local) < 0.26
        assert m.weight(clear, ids, local, local) > 0.97
    for name in m.ADAPTIVE:
        assert 0.25 <= m.weight(name, ids, d, local) <= 1
    assert m.weight("isolation", ids, d, local) > 0.99
    with pytest.raises(ValueError):
        m.weight("unknown", ids, d, local)


def test_isolation_changes_order_in_both_directions():
    x, local = make_panel()
    doc = ["doc_a_0", "doc_a_1", "doc_a_2"]
    raw = x["raw"]
    raw[doc[0]], raw[doc[1]], raw[doc[2]] = 0.5, 0.49, 0.3
    local.update(zip(doc, (0.1, 0.115, 0.1)))
    assert m.weight("isolation", doc, raw, local) == pytest.approx(1 / 1.05)
    assert m.arrange(x, local, "H")[0] == doc[0]
    assert m.rank(x, local)[0] == doc[1]

    raw[doc[2]] = 0.49
    local.update(zip(doc, (0.4, 0.43, 0.1)))
    assert m.weight("isolation", doc, raw, local) == pytest.approx(0.25 * (1 + 0.03 / 0.33))
    assert m.arrange(x, local, "H")[0] == doc[1]
    assert m.rank(x, local)[0] == doc[0]
    assert m.weight("isolation", doc[:2], raw, local) == 0.5
