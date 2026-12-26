"""Synthetic-only protocol and boundary checks for r005 A4."""
from copy import deepcopy
from pathlib import Path
import importlib.util

import pytest


spec = importlib.util.spec_from_file_location("a4_method", Path(__file__).with_name("method.py"))
method = importlib.util.module_from_spec(spec)
spec.loader.exec_module(method)


@pytest.mark.parametrize("text,expected", [
    ("What IS a comet?", True),
    ("WHO was a painter?", True),
    ("Where are the main archives of the royal collections of art now located?", True),
    ("What did she do during the war?", False),
    ("Who won in １９９７?", False),
    ("Which art museum?", False),
    ("When was the first show?", False),
    ("What did the workers of this small town do on their return?", False),
    ("Who is " + "artist " * 12, True),
    ("Who is " + "artist " * 13, False),
    ("", False),
])
def test_gate(text, expected):
    assert method.broad(text) is expected


def case():
    # Suffixes deliberately carry no positional information.
    a, b, c = "doc_x_8", "doc_x_0", "doc_x_3"
    other = [f"else{i}_x" for i in range(7)]
    seeds = [b, a, c, *other]
    raw = {a: .49, b: .5, c: .48, **dict.fromkeys(other, .4)}
    near = {a: [a, b], b: [a, b, c], c: [b, c], **{s: [s] for s in other}}
    x = dict(text="What is this?", seeds=seeds, raw=raw, near=near)
    local = {a: .51, b: .5, c: .51, **dict.fromkeys(other, .4)}
    return x, local, a, b, c


def test_plan_preserves_seed_order_and_uses_maximum_gap_and_corpus_ties():
    x, _, a, b, c = case()
    x["seeds"][:3] = [a, b, c]
    first, second, third = x["seeds"][3:6]
    extras = ["else0_left", "else0_right", "else1_left", "else2_left", "doc_x_right"]
    x["raw"].update(dict.fromkeys(extras, .39))
    x["raw"][extras[-1]] = .3
    x["near"][first] = [extras[0], first, extras[1]]
    x["near"][second] = [extras[2], second]
    x["near"][third] = [extras[3], third]
    x["near"][c].append(extras[-1])
    assert method.gaps(x)["doc_x"] == .5 - .4
    k = method.plan(x)
    assert k == x["seeds"] + [extras[-1], *extras[:3]]
    local = dict.fromkeys(k, .5)
    assert set(method.order(x, local)) == set(k)
    assert method.rank(x, local) == method.rank(x, {**local, extras[3]: 100.0})


def test_trigger_and_ungated_control_use_any_confirmed_first_seed():
    x, local, a, b, c = case()
    assert method.rerank(x, local, "H")[:3] == [b, a, c]
    assert method.order(x, local)[:3] == [a, b, c]
    x["text"] = "Who won in 1990?"
    assert method.order(x, local) == method.rerank(x, local, "H")
    assert method.rerank(x, local, "P")[:3] == [a, b, c]


def test_adjacency_is_checked_before_tail_penalty():
    x, local, a, b, c = case()
    local[c] = .55  # c wins by uncorrected F, but loses to b after tail penalty.
    assert method.rerank(x, local, "H")[:3] == [c, b, a]
    assert method.order(x, local)[:3] == [b, a, c]
    assert method.rerank(x, local, "wide_gate")[:3] == [a, b, c]
    x["text"] = "When did it happen?"
    assert method.rerank(x, local, "gate_head")[:3] == [b, a, c]
    assert method.rerank(x, local, "gate_tail")[:3] == [c, b, a]


def test_unconfirmed_boundaries_and_document_projection():
    x, local, a, b, c = case()
    # Replace the original head seed with a new singleton. a stays in K.
    x["seeds"][1] = "new_z"
    x["raw"]["new_z"] = .49
    x["near"]["new_z"] = ["new_z"]
    local["new_z"] = .46
    del x["near"][a]
    before = deepcopy((x, local))
    h = method.rerank(x, local, "H")
    assert h.index(b) < h.index(a)
    assert method.order(x, local) == h
    for name in ["H", "D", "L", *method.RULES]:
        complete = method.rerank(x, local, name)
        assert list(map(method.document, complete)) == list(map(method.document, h))
        assert sorted(complete) == sorted(method.plan(x))
    assert method.rank(x, local) == method.order(x, local)[:10]
    assert (x, local) == before


def test_h_first_seen_seed_bonus_and_stable_ties():
    x, local, a, b, c = case()
    for chunk in local:
        x["raw"][chunk] = local[chunk] = .5
    assert method.rerank(x, local, "H")[-3:] == [a, b, c]
    x["seeds"][:2] = [a, b]
    for name in ["H", "D", "L", *method.RULES]:
        assert method.rerank(x, local, name) == list(x["raw"])
