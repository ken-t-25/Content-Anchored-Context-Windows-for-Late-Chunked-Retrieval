"""Synthetic invariants for question gating, request identity and slot preservation."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("r004_a5", Path(__file__).with_name("method.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def synthetic():
    # The top three H slots alternate A/B/A. Seed order differs from corpus order.
    raw = {"topic_one_0": 0.885, "topic_one_1": 0.90, "topic_one_2": 0.35,
           "B_0": 0.886, **{f"other{i}_0": 0.70 - i * 0.05 for i in range(7)}}
    seeds = sorted(raw, key=raw.get, reverse=True)[:10]
    near = {s: [s] for s in seeds}
    near["topic_one_0"] = ["topic_one_0", "topic_one_1"]
    near["topic_one_1"] = ["topic_one_0", "topic_one_1", "topic_one_2"]
    return {"text": "Which team played first?", "seeds": seeds, "near": near,
            "raw": raw, "tokens": dict.fromkeys(raw, 200)}


@pytest.mark.parametrize("text,expected", [
    ("", 0.0),
    ("  Any five words are fine?  ", 0.06),
    ("one two three four five six seven", 0.06),
    ("one two three four five six seven eight", 0.0),
    ("  WHAT\tis one two three four five six?", 0.03),
    ("Who was one two three four five six seven eight nine?", 0.03),
    ("Where is one two three four five six seven eight nine ten?", 0.0),
    ("Who is player 99?", 0.0),
    ("What is an A３ device?", 0.0),
])
def test_form(text, expected):
    assert m.bonus(text) == expected


def test_full_slots_and_no_mutation():
    x = synthetic()
    original = deepcopy(x)
    requested = m.plan(x)
    assert requested == x["seeds"] + ["topic_one_2"]
    local = {c: x["raw"][c] for c in requested}
    before = dict(local)
    scores, h = m.base(x, local)
    updated = m.order(x, local)
    assert h[:3] == ["topic_one_1", "B_0", "topic_one_0"]
    assert updated[:3] == ["topic_one_0", "B_0", "topic_one_1"]
    assert updated[3:] == h[3:] and len(updated) == len(set(updated)) == len(requested)
    assert set(updated) == set(requested) and m.rank(x, local) == updated[:10]
    assert list(map(m.doc, updated)) == list(map(m.doc, h))
    assert x == original and local == before
    assert scores["topic_one_1"] - scores["topic_one_0"] == pytest.approx(0.045)
    x["text"] = "What is one two three four five six?"
    assert m.order(x, local) == h
    x["text"] = "Who won in 1999?"
    assert m.order(x, local) == h


def test_gains_ties_and_original_first_seed():
    x = synthetic()
    raw = x["raw"]
    raw["topic_one_0"] = 0.9000001
    gains, priors = m._priors(x)
    assert gains["topic_one"] == raw["topic_one_0"] - raw[x["seeds"][-1]]
    assert priors["topic_one"] == 0 and priors["B"] == 0.06
    assert m.plan(x)[:10] == x["seeds"]
    raw["topic_one_0"] = raw["topic_one_1"]
    x["text"] = ""
    result = m.order(x, {c: raw[c] for c in reversed(m.plan(x))})
    assert result.index("topic_one_0") < result.index("topic_one_1")


def test_extra_limit_stable_ties_and_local_scope():
    x = synthetic()
    for i in range(7):
        seed, neighbor = f"other{i}_0", f"other{i}_1"
        x["near"][seed].append(neighbor)
        x["raw"][seed] = 0.4
        x["raw"][neighbor] = 0.39
        x["tokens"][neighbor] = 300
    k = m.plan(x)
    assert k == x["seeds"] + ["topic_one_2", "other0_1", "other1_1", "other2_1"]
    local = {c: x["raw"][c] for c in k}
    assert set(m.order(x, local)) == set(k)
    del local[k[-1]]
    with pytest.raises(KeyError):
        m.rank(x, local)


def test_only_known_leads_and_deep_slots_can_move():
    slots = [f"other{i}_0" for i in range(9)] + ["a_1", "a_0"]
    scores = dict.fromkeys(slots, 0.5)
    scores["a_0"] = 0.49
    x = {"seeds": slots[:10], "near": {s: [s] for s in slots[:10]}}
    x["near"]["a_1"] = ["a_0", "a_1"]
    assert m.rerank(x, scores, slots, 0.06) == slots
    x["seeds"] = slots[:9] + ["a_0"]
    x["near"]["a_0"] = ["a_0", "a_1"]
    assert m.rerank(x, scores, slots, 0.06) == slots[:9] + ["a_0", "a_1"]


def test_no_neighbors():
    k = [f"d_{i}_0" for i in range(10)]
    x = dict(seeds=k, near={s: [s] for s in k}, raw=dict.fromkeys(k, 0.5), text="When?")
    assert m.plan(x) == m.order(x, x["raw"]) == m.rank(x, x["raw"]) == k
