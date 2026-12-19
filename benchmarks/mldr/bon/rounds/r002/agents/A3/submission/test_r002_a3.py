"""Synthetic cases only. No access to labels or the panel."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("r002_a3_tested", Path(__file__).with_name("method.py"))
method = importlib.util.module_from_spec(spec)
spec.loader.exec_module(method)


def test_margin_inclusive_and_unrequested_ignored():
    seeds = [f"doc_{i}_1" for i in range(10)]
    raw = {c: 0.8 for c in seeds}
    raw["doc_0_2"] = 0.8 - 0.03
    raw["doc_1_2"] = 0.8 - 0.0300001
    x = {"raw": raw, "seeds": seeds}
    requested = method.plan(x)
    assert requested == seeds + ["doc_0_2"]
    local = {c: 0.5 for c in requested}
    ranked = method.rank(x, local)
    assert ranked == seeds
    assert method.rank(x, {**local, "doc_1_2": 100.0}) == ranked
    del local[seeds[0]]
    with pytest.raises(KeyError):
        method.rank(x, local)


@pytest.mark.parametrize("docs", [1, 2, 10])
def test_exactly_ten_ties_use_corpus_order(docs):
    seeds = [f"long_doc_{i % docs}_{i}" for i in range(10)]
    raw = {c: 0.9 for c in reversed(seeds)}
    x = {"raw": raw, "seeds": seeds}
    assert method.rank(x, {c: 0.6 for c in seeds}) == list(raw)


def test_replace_weakest_repeats_preserving_first_and_all_sources():
    seeds = [f"long_doc_{i}_0" for i in range(10)]
    raw = {c: 0.9 if i == 0 else 0.8 for i, c in enumerate(seeds)}
    extra = ["long_doc_0_1", "long_doc_0_2"]
    raw.update(dict.fromkeys(extra, 0.78))
    x = {"raw": raw, "seeds": seeds}
    local = {c: 0.8 for c in raw}
    plain, rewarded = method._orders(x, local)
    assert plain[:10] == seeds
    assert rewarded[:3] == [seeds[0], *extra]
    assert method.rank(x, local) == seeds


def test_reserve_only_missing_sources_and_keep_rewarded_order():
    rewarded = ["a_3", "a_4", "b_0", "a_1", "a_5", "b_4", "a_6", "b_6", "d_3", "a_0", "c_2", "e_2"]
    plain = ["c_2"] + [c for c in rewarded if c not in {"c_2", "d_3"}] + ["d_3"]
    # d occurs only in rewarded top ten, c only in plain top ten, e in neither.
    assert method._reserve(plain, rewarded, 10) == rewarded[:9] + ["c_2"]


def test_one_source_long_pool():
    raw = {f"a_{i}": 0.8 for i in range(15)}
    x = {"raw": raw, "seeds": list(raw)[:10]}
    local = {c: i / 20 for i, c in enumerate(raw)}
    assert method.rank(x, local) == list(reversed(raw))[:10]
