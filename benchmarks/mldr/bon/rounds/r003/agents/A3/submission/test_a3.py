"""Synthetic cases only. Load this seat's entry point even in a multi-seat test run."""
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

SPEC = spec_from_file_location("r003_a3", Path(__file__).with_name("method.py"))
method = module_from_spec(SPEC)
SPEC.loader.exec_module(method)


def fixture(seeds, extras=()):
    raw = dict.fromkeys([*extras, *reversed(seeds)], 0.0)
    near = {}
    for c in seeds:
        doc, number = c.rsplit("_", 1)
        near[c] = [v for i in (-1, 0, 1) if (v := f"{doc}_{int(number)+i}") in raw]
    return dict(raw=raw, seeds=seeds, near=near)


def test_tied_order_and_unique_requests():
    seeds = [f"d_{i}_2" for i in range(10)]
    extra = ["d_8_1", "d_2_3", "d_0_1", "d_7_3", "d_1_1", "d_2_1"]
    x = fixture(seeds, extra)
    untouched = deepcopy(x)
    request = method.plan(x)
    assert request == seeds + extra[:4]
    local = dict.fromkeys(request, 0.0)
    assert method.rank(x, local) == extra[:4] + seeds[::-1][:6]
    assert method.rewards(x, local) == {f"d_{i}": 0.0 for i in range(10)}
    assert x == untouched


def test_count_disconnected_runs_and_unsorted_seed_max():
    seeds = ["p_q_3", "p_q_1", "r_1", "p_q_2", "p_q_6", "r_5",
             "s_0", "r_3", "s_1", "t_0"]
    x = fixture(seeds, ["s_2", "r_2", "r_4", "p_q_4", "p_q_5"])
    x["raw"].update({"p_q_3": .125, "p_q_1": .5, "r_1": .25, "s_0": .125})
    # p_q_2 bridges two earlier seeds. Each of the shared candidates is requested once.
    request = method.plan(x)
    assert request == seeds + ["p_q_4", "p_q_5", "r_2", "r_4"]
    bonus = method.rewards(x, dict.fromkeys(request, 1.))
    assert bonus == {"p_q": .75 + 1.5*(1-1/2)/4, "r": .375 + 1.5*(1-1/3)/4,
                     "s": .1875, "t": 0.0}


def test_single_document_and_short_pool():
    seeds = [f"all_{i}" for i in range(10)]
    x = fixture(seeds)
    x["raw"][seeds[0]] = .5
    assert method.plan(x) == seeds
    local = dict.fromkeys(seeds, 0.0)
    assert method.rewards(x, local) == {"all": .75}
    assert method.rank(x, local) == seeds[:1] + seeds[:0:-1]


def test_independent_documents_reduce_to_half_within_requested_set():
    seeds = [f"doc_{i}_1" for i in range(10)]
    x = fixture(seeds, ["doc_0_0", "doc_0_2"])
    x["raw"][seeds[0]] = .25
    local = dict.fromkeys(method.plan(x), 0.)
    local.update({"doc_0_0": .125, "doc_0_2": .25, "doc_1_1": .5})
    assert method.rewards(x, local)["doc_0"] == .375
    assert method.rank(x, local)[:4] == ["doc_0_1", "doc_0_2", "doc_0_0", "doc_1_1"]
