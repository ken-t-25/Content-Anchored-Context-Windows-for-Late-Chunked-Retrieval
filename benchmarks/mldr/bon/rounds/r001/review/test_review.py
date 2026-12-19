"""Synthetic unit cases for the Main audit and descriptive comparisons."""
import math

import pytest
from audit_replays import metrics, summarize
from contrasts import breakdown, matched


def toy():
    ids = [str(i) for i in range(12)]
    return {"gold":"1", "x":{"raw":dict.fromkeys(ids,0.), "tokens":dict.fromkeys(ids,8)},
            "signatures":{i:str(int(i)//2) for i in ids}}, ids


def test_accounting_and_rank():
    row, ids = toy()
    m = metrics(row, ids[:10], ids[:3])
    assert m["ndcg10"]==pytest.approx(1/math.log2(3))
    assert m["hit1"]==0 and m["recall10"]==1
    assert (m["targets"],m["windows"],m["tokens"],m["active"])==(3,2,16,1)
    zero = metrics(row, ids[2:], [])
    assert not any(zero.values())
    summary = summarize("check",[m,zero],[zero,zero])
    assert summary["rescued"]==1 and summary["lost"]==0 and summary["p95_tokens"]==16


def test_guardrails():
    row, ids = toy()
    for top, paid in ((ids[:9],[]), (ids[:9]+["0"], []), (ids[:9]+["bad"], []),
                      (ids[:10], ["0","0"]), (ids[:10], ["not_in_pool"])):
        with pytest.raises(ValueError):
            metrics(row,top,paid)
    row["x"]["tokens"]["0"] = 9
    with pytest.raises(ValueError):
        metrics(row,ids[:10],ids[:2])


def test_metric_decomposition():
    row, ids = toy()
    a, b, z = (metrics(row,r,[]) for r in (ids[1:11],ids[:10],ids[2:]))
    d = breakdown("left","right",[a,b,z,a],[b,z,a,a],["s1","s1","s2","s3"])
    assert d["delta"] == pytest.approx(0)
    assert (d["improved"],d["worsened"],d["rescued"],d["lost"])==(2,1,1,1)
    assert d["rank_contribution"]==pytest.approx((1-b["ndcg10"])/4)
    assert d["coverage_contribution"]==pytest.approx(-d["rank_contribution"])


def test_interpolate_mean_cost():
    row, ids = toy()
    zero = metrics(row, ids[2:], [])
    high = metrics(row, ids[1:11], ids[:4])
    mix = matched("half",{"half":[zero,high]}, {"Z":[zero]*2,"H":[high]*2},["a","b"])
    assert mix["p_upper"]==.5 and mix["delta"]==0
    exact = matched("all",{"all":[high]*2}, {"Z":[zero]*2,"H":[high]*2},["a","b"])
    assert exact["lower"]==exact["upper"]=="H" and exact["delta"]==0
