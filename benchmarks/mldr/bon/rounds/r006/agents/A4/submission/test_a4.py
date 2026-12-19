"""Synthetic checks independent of the private panel."""
import copy
import json
from pathlib import Path

import numpy as np

import fit
import method
import replay


CONFIG = json.loads(Path(__file__).with_name("config.json").read_bytes())


def fixture():
    names = ["A_src"] + list("BCDEFGHI")
    seeds = ["A_src_0", "A_src_1"] + [d + "_0" for d in names[1:]]
    raw = {d + "_" + str(i): 0.5 if i == 0 else 0.4 for d in names for i in (0, 1)}
    raw["A_src_0"], raw["A_src_1"] = 0.9, 0.900001
    near = {s: [method.doc(s) + "_0", method.doc(s) + "_1"] for s in seeds}
    return dict(raw=raw, seeds=seeds, near=near, tokens=dict.fromkeys(raw, 300))


def test_plan_raw_ties_and_true_max():
    x = fixture()
    expected = x["seeds"] + ["B_1", "C_1", "D_1", "E_1"]
    assert method.plan(x) == expected
    gain, lead = method._anchors(x)
    assert gain["A_src"] == 0.900001 - 0.5
    assert lead["A_src"] == 0.06
    x["seeds"][:2] = reversed(x["seeds"][:2])
    assert method._anchors(x)[1]["A_src"] == 0.0
    x["raw"]["I_1"] = 0.49
    assert method.plan(x)[10:] == ["I_1", "B_1", "C_1", "D_1"]


def test_local_ties_and_full_refill():
    x = fixture()
    local = dict.fromkeys(reversed(method.plan(x)), 0.3)
    h = method.slots(x, local)
    assert h[:4] == ["A_src_1", "A_src_0", "B_0", "C_0"]
    assert h[-4:] == ["B_1", "C_1", "D_1", "E_1"]
    tied = method.refill(x, h, local)
    assert tied[:2] == ["A_src_0", "A_src_1"]
    assert tied[-4:] == h[-4:]
    local["B_1"] = 0.31
    swapped = method.refill(x, h, local)
    assert swapped[2] == "B_1" and swapped[10] == "B_0"
    assert list(map(method.doc, swapped)) == list(map(method.doc, h))


def test_visible_features_and_no_text():
    x = fixture()
    local = dict.fromkeys(method.plan(x), 0.5)
    z = method.features(x, local)
    assert z["A_src_0"][2] == x["raw"]["A_src_1"] - 0.9
    assert z["A_src_1"][2] == 0
    assert z["B_1"][2] == 0.5 - 0.4
    assert z["B_1"][-3:] == (0, 0, 0)
    assert z["A_src_0"][-3:] == (1, 1, 0)
    assert z["A_src_1"][-3:] == (1, 0, 1)
    assert set(z) == set(local)
    assert fit.training_group(x, local, "absent_0") is None
    assert fit.training_group(x, local, "I_0") is None


def test_no_expansion_and_raw_stability():
    ids = [f"doc_{d}_0" for d in range(10)]
    x = dict(seeds=ids[::-1], raw=dict.fromkeys(ids, 0.8),
             tokens=dict.fromkeys(ids, 20), near={c: [c] for c in ids})
    assert method.plan(x) == ids[::-1]
    assert method.learned_order(x, x["raw"], [0.0] * 7) == ids


def test_solver_and_repeatability():
    a = np.zeros((2, len(method.FEATURES)))
    a[1, 0] = 2
    groups = [(a, 1)] * 3 + [(a, 0)]
    result = fit.fit(groups, CONFIG)
    assert result == fit.fit(groups, CONFIG)
    assert result["rms"] == [1.0] * 7
    beta = result["weights"][0]
    assert beta > 0 and result["weights"][1:] == [0.0] * 6
    assert abs(2 * (1 / (1 + np.exp(-2 * beta)) - 0.75)
               + CONFIG["ridge"] * beta) <= CONFIG["gradient_tolerance"]


def test_held_data_do_not_change_fit():
    rows = []
    for i in range(15):
        x = fixture()
        rows.append(dict(qid=str(i), source=str(i // 2), gold="A_src_0", x=x,
                         local=dict.fromkeys(x["raw"], 0.5)))
    requests = [method.plan(r["x"]) for r in rows]
    folds, first = replay.train(rows, requests, CONFIG)
    assert folds[0] == folds[1] and len(set(folds)) == 5
    changed = copy.deepcopy(rows)
    changed[0]["local"]["A_src_0"] = 1000.0
    changed[0]["gold"] = "A_src_1"
    _, second = replay.train(changed, requests, CONFIG)
    assert first[folds[0]] == second[folds[0]]
    assert first[None] != second[None]


def test_order_and_rank_without_mutation(monkeypatch):
    x = fixture()
    local = dict.fromkeys(method.plan(x), 0.5)
    before = copy.deepcopy((x, local))
    monkeypatch.setattr(method, "_frozen_weights", lambda: (2, 1, 0, 0, 0, 0, 0))
    h = method.slots(x, local)
    assert method.order(x, local) == h
    assert method.rank(x, local) == h[:10]
    assert before == (x, local)
