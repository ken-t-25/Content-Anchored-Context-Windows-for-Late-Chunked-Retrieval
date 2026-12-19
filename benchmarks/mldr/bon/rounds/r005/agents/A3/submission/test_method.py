"""Synthetic checks for request order, slot conservation and the A3 veto."""
import copy
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("r005_a3_method", Path(__file__).with_name("method.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def _end_case():
    a, b = "with_under_end", "with_under_mid"
    tail = [f"other{i}_unit" for i in range(8)]
    seeds = [a, b] + tail
    raw = {"with_under_prev": 0.1, b: 0.48, a: 0.5, **dict.fromkeys(tail, 0.2)}
    near = {a: [b, a], b: ["with_under_prev", b, a], **{c: [c] for c in tail}}
    x = dict(raw=raw, seeds=seeds, near=near)
    local = {c: 0.0 for c in m.plan(x)}
    local.update({a: 0.4, b: 0.42})
    return x, local, a, b


def test_contested_end_guard_and_full_order():
    x, local, a, b = _end_case()
    before = copy.deepcopy((x, local))
    h, proposals = m._proposals(x, local)
    assert h[0] == a and proposals[m._doc(a)][0] == b
    got = m.order(x, local)
    assert got[0] == a
    assert list(map(m._doc, got)) == list(map(m._doc, h))
    assert len(got) == len(set(got)) == 11 and set(got) == set(m.plan(x))
    assert m.rank(x, local) == got[:10]
    assert before == (x, local)
    local.pop("with_under_prev")
    with pytest.raises(KeyError):
        m.rank(x, local)


def test_veto_requires_both_margin_and_conflict():
    x, local, a, b = _end_case()
    local[b] = local[a]
    assert m.rank(x, local)[0] == b
    local[b] = local[a] + 0.01
    x["raw"][b] = 0.49
    assert m.rank(x, local)[0] == b
    x["raw"].update({a: 0.015, b: 0.0})
    assert not m._protect(a, b, x, local)
    x["raw"][a] = 0.016
    assert m._protect(a, b, x, local)
    del x["near"][a]
    assert not m._protect(a, b, x, local)


def test_nonleading_doc_is_left_to_p():
    x, local, a, b = _end_case()
    local[x["seeds"][2]] = 3.0
    h, groups = m._proposals(x, local)
    assert h[0] == x["seeds"][2] and h.index(a) < h.index(b)
    assert m.order(x, local) == m._refill(h, groups)
    assert m.order(x, local).index(b) < m.order(x, local).index(a)


def test_request_order_and_tied_extras():
    seeds = [f"d{i}_seed" for i in range(10)]
    extras = [f"d{i}_extra" for i in range(9, -1, -1)]
    raw = {**dict.fromkeys(extras, 0.1), **dict.fromkeys(seeds, 0.2)}
    raw[seeds[0]] = 0.3
    x = dict(seeds=seeds, raw=raw, near={c: [c, f"d{i}_extra"] for i, c in enumerate(seeds)})
    assert m.plan(x) == seeds + [extras[-1]] + extras[:3]
    used = dict.fromkeys(m.plan(x), 0.0)
    assert m.order(x, used)[:11] == [seeds[0], extras[-1]] + seeds[1:]


def test_seed_order_and_true_gain_are_distinct():
    x, local, a, b = _end_case()
    x["raw"][b] = 0.50000001
    assert m.plan(x)[:2] == [a, b]
    assert m._gains(x)[m._doc(a)] == x["raw"][b] - x["raw"][x["seeds"][9]]


def test_visible_title_and_end_adjustments_use_unmodified_scores():
    group = ["q_first", "q_next", "q_last"]
    f = dict(zip(group, [0.99, 1.0, 1.01]))
    near = {group[0]: group[:2], group[2]: group[1:]}
    score = m._prior(group, near, f)
    assert score[group[0]] == 0.99  # Last won the unmodified comparison.
    assert score[group[2]] == 1.01 - 0.06
    f[group[2]] = 1.0
    del near[group[2]]
    score = m._prior(group, near, f)
    assert score[group[0]] == 0.99 + 0.02  # Right neighbor wins a tie in corpus order.
    assert score[group[2]] == 1.0
    assert m._prior(group, {}, f) == f


def test_first_seed_controls_h_but_any_title_seed_can_get_p_reward():
    x, local, a, b = _end_case()
    first = "with_under_prev"
    x["seeds"][2] = first
    x["near"][first] = [first, b]
    del x["raw"]["other0_unit"], x["near"]["other0_unit"], local["other0_unit"]
    x["raw"].update({a: 0.48, b: 0.5, first: 0.495})
    local.update({a: 0.2, b: 0.4, first: 0.4, "other1_unit": 1.87})
    # H scores 2.30 for b and 2.33 for other1. A misplaced title bonus flips them.
    h, groups = m._proposals(x, local)
    assert h[0] == "other1_unit" and h[1] == b
    assert groups[m._doc(first)][0] == first


def test_raw_order_breaks_ties_and_top_ten_can_change_membership():
    x, local, a, b = _end_case()
    x["raw"].update({a: 0.2, b: 0.2, "with_under_prev": 0.2})
    local.update({a: 0.0, b: 0.0})
    assert m._layout(x, local)[1][-3:] == ["with_under_prev", b, a]
    local[a] = 0.01
    full = m.order(x, local)
    assert full[-3:] == ["with_under_prev", b, a]
    assert a in m._layout(x, local)[1][:10] and a not in full[:10]
