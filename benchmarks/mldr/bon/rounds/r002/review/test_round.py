"""Small inputs only. Exercises logic added specifically for the second round."""
import pytest

from pools import pool, bonus, rank, conditions, check_seat
from analysis import item, paired_stat


def sample():
    seeds = ["a_0","b_x_3","a_1"]+[f"d{i}_1" for i in range(7)]
    raw = {"a_2":.47, "b_x_4":.46, "b_x_2":.45, "d0_2":.46, "d3_2":.46, "d2_2":.42}
    raw.update(dict.fromkeys(seeds,.5))
    raw.update(a_0=.8,a_1=.6,b_x_3=.7)
    near = {c:[c] for c in seeds}
    near.update(a_0=["a_0","a_1"],a_1=["a_0","a_1","a_2"],
                b_x_3=["b_x_2","b_x_3","b_x_4"])
    return dict(seeds=seeds,raw=raw,near=near,tokens=dict.fromkeys(raw,256))


def test_pools():
    x = sample()
    assert pool(x,"M")==["a_2",*x["seeds"]]
    assert pool(x,"R")==["a_2","b_x_4","d0_2","d3_2",*x["seeds"]]
    assert pool(x,"C3")==["a_2","b_x_4","b_x_2",*x["seeds"]]
    assert pool(x,"full")==list(x["raw"])


def test_doc_reward_and_zero_bill():
    x = sample()
    b = bonus(x)
    assert b["b_x_4"]==pytest.approx(.6)
    assert b["a_0"]==b["a_1"]==b["a_2"]==pytest.approx(.9)
    outcomes = {k:(top,req) for k,top,req in conditions(x,x["raw"])}
    assert outcomes["M"][1]==outcomes["M+B"][1]
    assert outcomes["raw_M+B"][1]==[]
    assert outcomes["raw_M+B"][0]==outcomes["M+B"][0]
    assert "a_2" in outcomes["M+B"][0] and "a_2" not in outcomes["M"][0]
    assert outcomes["M+B"][0].index("a_1")<outcomes["M+B"][0].index("a_2")


def test_missing_request_and_intervention():
    x = sample()
    outcomes = {k:(top,req) for k,top,req in conditions(x,x["raw"])}
    top, requested = outcomes["M+B"]
    check_seat("A1",x,x["raw"],top,requested,outcomes)
    with pytest.raises(ValueError):
        check_seat("A1",x,x["raw"],list(reversed(top)),requested,outcomes)
    with pytest.raises(ValueError):
        rank(x,requested,x["raw"],None)


def test_source_vs_chunk():
    x = sample()
    row = dict(gold="a_2",source="a",x=x,signatures={})
    m = item(row,x["seeds"],[])
    assert m["doc10"]==m["doc1"]==1
    assert m["other_same"]==2 and m["docs"]==9
    assert m["ndcg10"]==m["recall10"]==m["hit1"]==m["tokens"]==0
    d = paired_stat("a","b",{"a":[m,m],"b":[m,m]},["s","t"],"docs")
    assert d["delta"]==d["ci_low"]==d["ci_high"]==0


def test_gate_bill_and_tail():
    from costs import bill
    amounts = bill("off",list(range(1,21)),[0]*20)
    assert amounts["extra_raw"]==10.5 and amounts["p95_extra_raw"]==19
    assert amounts["mean_tokens"]==amounts["max_tokens"]==0


def test_paid_positive_and_ranking_changes():
    from pathways import stats
    missed = dict(rank=0,head="a",doc10=0,tokens=1)
    hit = dict(rank=1,head="b",doc10=1,tokens=2)
    s = stats("A","B",[dict(A=hit,B=missed),dict(A=missed,B=hit)],"both")
    assert s["delta"]==0 and s["head_change"]==2
    assert s["rescued"]==s["lost"]==s["first_gain"]==s["first_loss"]==1
    assert s["doc_gain"]==s["doc_loss"]==1
