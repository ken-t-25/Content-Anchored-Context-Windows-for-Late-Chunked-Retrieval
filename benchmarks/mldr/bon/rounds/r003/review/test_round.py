"""Synthetic tests for r003 control construction and access checks."""
from types import SimpleNamespace
import numpy as np
import pytest

from design import controls, gaps, doc, ranked, verify_policy, measure
from bootstrap import intervals
from compare import score, contrast, unpack, gate_expected
from evaluate import interval


def fixture(gap=.01):
    s = ["a_a_0","b_2"]+[f"d{i}_0" for i in range(8)]
    raw = dict.fromkeys(s, .5)
    raw[s[0]] = .8
    raw[s[1]] = .8-gap
    raw.update({"b_3":.45,"a_a_1":.40,"d0_1":.47,"d1_1":.47,"d2_1":.47,"d3_1":.46})
    x = dict(seeds=s,raw=raw,near={k:[c for c in raw if doc(c)==doc(k)] for k in s})
    return x,dict(raw)


def test_fixed_allocation_reward_order_and_ties():
    x,l = fixture()
    r = controls(x,l)
    assert r["K100"][1]==x["seeds"]+["b_3","a_a_1","d0_1","d1_1"]
    assert r["K0"][1]==r["K50"][1]==r["K100"][1]
    assert r["K100"][0][0]=="a_a_0" and "a_a_1" in r["K100"][0]
    assert r["K0"][0]==x["seeds"]
    assert r["combo"]==r["K100"]
    assert r["combo"][1]!=r["prior_gate"][1]
    assert doc("a_a_1")=="a_a"


def test_closed_and_unsupported_requests():
    x,l = fixture(.04)
    r = controls(x,l)
    assert r["combo"]==r["closed"]==r["prior_gate"]
    assert r["combo"][1]==[] and "a_a_1" not in r["combo"][0]
    assert r["gate_keep"]==r["independent"]
    bad = dict(ranking=r["K100"][0],requested=[])
    with pytest.raises(ValueError):
        verify_policy("A6",None,{},bad,r)


def test_gate_exact_boundary():
    x,l = fixture()
    for c in x["raw"]:
        x["raw"][c]=0.
    x["raw"][x["seeds"][0]]=.025
    assert controls(x,l)["combo"][1]
    x["raw"][x["seeds"][0]]=np.nextafter(.025,1.)
    assert controls(x,l)["combo"][1]==[]


def test_request_guard_and_reversed_input():
    x,l=fixture()
    refs=controls(x,l)
    top,paid=refs["K100"]
    b = {d:3*v for d,v in gaps(x).items()}
    assert ranked(x,paid,{c:l[c] for c in reversed(paid)},b)==top
    row = dict(x=x,local=l)
    method=SimpleNamespace(rewards=lambda x,ll:b)
    verify_policy("A1",method,row,dict(ranking=top,requested=paid),refs)
    for pred in (dict(ranking=top,requested=paid[:-1]),dict(ranking=top[::-1],requested=paid)):
        with pytest.raises(ValueError):
            verify_policy("A2",method,row,pred,refs)
    with pytest.raises(ValueError):
        ranked(x,paid,l,b)
    with pytest.raises(ValueError):
        ranked(x,paid,{c:l[c] for c in paid},{**b,"b":float("nan")})


def test_source_and_chunk_are_separate():
    x,l=fixture()
    row=dict(x=x,gold="a_a_1",source="a_a",signatures={})
    m=measure(row,x["seeds"],[])
    assert m["doc10"]==m["doc1"]==1 and m["ndcg10"]==m["recall10"]==m["tokens"]==0


def test_bootstrap_agreement_and_cluster_guard():
    columns=[np.asarray([0.,1.,-1.,.07]),np.asarray([.3,-.02,.01,.04])]
    ids=list("abcd")
    expected=[interval(c,ids,reps=1234) for c in columns]
    np.testing.assert_allclose(intervals(columns,ids,draws=1234),expected,atol=1.e-12)
    with pytest.raises(ValueError):
        intervals(columns,list("abba"))


def test_contrast_and_random_expectation():
    pack=lambda rank,t:[rank,int(rank>0),2,t,"c",0,0]
    d = unpack([{"out":{"K100":pack(1,25),"closed":pack(0,0),"A6":pack(1,25)}},
                {"out":{"K100":pack(2,75),"closed":pack(1,0),"A6":pack(1,0)}}])
    pair = contrast(d["K100"],d["closed"],np.ones(2,dtype=bool))
    assert pair["rescued"]==pair["from_first"]==1
    assert pair["delta"]==pytest.approx(pair["rank_contribution"]+pair["coverage_contribution"])
    cost,active=gate_expected(d)
    assert cost[0]["probability"]==.25 and active[0]["probability"]==.5
    assert cost[0]["tokens"]==12.5 and score(np.asarray([0,1])).tolist()==[0.,1.]


def test_source_reward_limit():
    from limits import best_rank,points
    x,l=fixture()
    row=dict(x=x,local=l,source="a_a",gold="a_a_1")
    assert best_rank(row,x["seeds"])==0
    assert best_rank(row,controls(x,l)["K100"][1])==2
    assert points(1)==1. and points(11)==points(0)==0.
