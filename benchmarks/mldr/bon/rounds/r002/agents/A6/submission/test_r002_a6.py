from copy import deepcopy
from pathlib import Path
import importlib.util

import pytest


spec = importlib.util.spec_from_file_location("r002_a6", Path(__file__).with_name("method.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def case(local_b, local_c):
    raw = {"a_0": .80, "b_0": .79, "c_0": .73}
    raw.update({f"tail_{i}": .60 for i in range(7)})
    x = {"raw": raw, "seeds": list(raw)}
    raw.update({"a_1": .60 - .03, "b_1": .5699})
    local = {c: .50 for c in m.plan(x)}
    local.update(a_0=.70, b_0=local_b, c_0=local_c)
    return x, local


def test_margin_and_doc_boundaries():
    x, local = case(.74, .75)
    assert m.plan(x) == x["seeds"] + ["a_1"]
    assert m.doc("a_b_0") == "a_b"
    assert m.scores(x, local)[1]["a_1"] == pytest.approx(2 * .57 + .50 + .60)


@pytest.mark.parametrize("local_c,winner", [(.75, "a_0"), (.71, "b_0")])
def test_change_of_document_requires_support(local_c, winner):
    x, local = case(.74, local_c)
    before = deepcopy((x, local))
    f, fb = m.scores(x, local)
    assert m.top10(f)[0] == "b_0" and m.top10(fb)[0] == "a_0"
    result = m.rank(x, local)
    assert result == [winner] + [c for c in m.top10(fb) if c != winner]
    assert len(set(result)) == 10
    assert result == m.rank(x, dict(reversed(list(local.items()))))
    assert before == (x, local)


def test_same_source_segment_and_missing_score():
    x, local = case(.70, .71)
    local["a_1"] = 1.2
    assert m.rank(x, local)[0] == "a_1"
    del local["a_1"]
    with pytest.raises(KeyError):
        m.rank(x, local)


def test_ties_follow_corpus_order():
    raw = {f"doc_{i}": .80 for i in range(12)}
    x = {"raw": raw, "seeds": list(raw)[:10]}
    assert m.rank(x, dict.fromkeys(reversed(raw), .80)) == x["seeds"]
