"""Synthetic tests for r005 control construction and access checks."""
from types import SimpleNamespace
import numpy as np
import pytest

from design import boundary_order, controls, project, doc, diagnostics, verify_policy, measure
from bootstrap import intervals
from compare import score, contrast, unpack, gate_expected
from evaluate import interval


def fixture(gap=.01):
    s = ["a_a_0","b_2"]+[f"d{i}_0" for i in range(8)]
    raw = dict.fromkeys(s, .5)
    raw[s[0]] = .8
    raw[s[1]] = .8-gap
    raw.update({"b_3":.45,"a_a_1":.40,"d0_1":.47,"d1_1":.47,"d2_1":.47,"d3_1":.46})
    raw={"b_1":.12,**raw}
    x = dict(text="what is this",seeds=s,raw=raw,near={k:[c for c in raw if doc(c)==doc(k)] for k in s})
    return x,dict(raw)


def test_whole_pool_projection_and_tail_promotion():
    slots=["a_0"]+[f"x{i}_0" for i in range(9)]+["a_1"]
    order=list(reversed(slots))
    assert project(slots,order)==["a_1",*slots[1:10],"a_0"]
    for bad in (order[:-1],order+["a_0"],order[1:]+["a_0"],order[1:]+["z_2"]):
        with pytest.raises(ValueError):
            project(slots,bad)


def test_fixed_k_and_position_precedence():
    x,l=fixture()
    r,s=controls(x,l)
    assert r["H"][1]==x["seeds"]+["b_3","a_a_1","d0_1","d1_1"]
    assert r["combo"]==r["P"] and r["G"]==r["H"]
    assert doc("a_a_1")=="a_a"
    # A leading seed in the middle of a document gets no document head adjustment.
    l["b_2"]+=.08
    r,s=controls(x,l)
    assert r["H"][0][0]=="a_a_0" and r["K100"][0][0]=="b_2"
    assert all(r[m][1]==r["H"][1] for m in ("D","L","G","K100"))


def test_local_disagreement_respects_slots():
    x,l=fixture()
    l["a_a_1"]=1.
    r,s=controls(x,l)
    assert r["L"][0][0]=="a_a_1" and r["D"][0][0]=="a_a_0"
    for m in ("D","L","H","D+L","5D+L"):
        assert list(map(doc,r[m][0]))==list(map(doc,s[:10]))


def test_closed_and_unsupported_requests():
    x,l=fixture(.04)
    r,s=controls(x,l)
    assert r["combo"]==r["closed"]==r["G"]
    assert r["combo"][1]==[] and "a_a_1" not in r["combo"][0]
    with pytest.raises(ValueError):
        verify_policy("A6",None,{},dict(ranking=r["H"][0],requested=r["H"][1]),r,s)


def test_gate_exact_boundary():
    x,l=fixture()
    for c in x["raw"]:
        x["raw"][c]=0.
    x["raw"][x["seeds"][0]]=.025
    assert controls(x,l)[0]["combo"][1]
    x["raw"][x["seeds"][0]]=np.nextafter(.025,1.)
    assert controls(x,l)[0]["combo"][1]==[]


def test_verify_policy_rejects_wrong_ranking_and_request():
    x,l=fixture()
    r,s=controls(x,l)
    top,k=r["H"]
    row=dict(x=x,local=l)
    def order(x,loc):
        assert list(loc)==k
        return s
    method=SimpleNamespace(order=order)
    verify_policy("A1",method,row,dict(ranking=top,requested=k),r,s)
    for t,p in ((top,k[:-1]),(top[::-1],k),(top,k[::-1])):
        with pytest.raises(ValueError):
            verify_policy("A1",method,row,dict(ranking=t,requested=p),r,s)


def test_missed_cases_are_mutually_exclusive():
    x,l=fixture()
    r,s=controls(x,l)
    ids={c:(doc(c),int(c.rsplit("_",1)[1])) for c in [*x["raw"],"z_0"]}
    def diag(c):
        return diagnostics(dict(x=x,local=l,gold=c,source=doc(c),qid="q"),ids,r,s)
    assert diag("a_a_0")["why"]=="already_first"
    assert diag("a_a_1")["why"]=="can_promote" and diag("a_a_1")["best"]==1
    assert diag("b_2")["why"]=="wrong_document_first"
    assert diag("b_1")["why"]=="outside_shortlist"
    assert diag("z_0")["why"]=="outside_pool"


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
    pack=lambda rank,t:[rank,int(rank>0),2,t,"c",0,0,"d",1,0]
    d = unpack([{"out":{"P":pack(1,25),"closed":pack(0,0),"A6":pack(1,25)}},
                {"out":{"P":pack(2,75),"closed":pack(1,0),"A6":pack(1,0)}}])
    pair = contrast(d["P"],d["closed"],np.ones(2,dtype=bool))
    assert pair["rescued"]==pair["from_first"]==1
    assert pair["delta"]==pytest.approx(pair["rank_contribution"]+pair["coverage_contribution"])
    cost,active=gate_expected(d)
    assert cost[0]["probability"]==.25 and active[0]["probability"]==.5
    assert cost[0]["tokens"]==12.5 and score(np.asarray([0,1])).tolist()==[0.,1.]


def test_historical_p_guard_and_end():
    x={"raw":{"doc_0":.30,"doc_1":.30,"doc_2":.30},
       "near":{"doc_0":["doc_0","doc_1"],"doc_2":["doc_1","doc_2"]}}
    slot=["doc_1","doc_2","doc_0"]
    local={"doc_0":.1,"doc_1":.11,"doc_2":.109}
    assert boundary_order(x,local,slot)==["doc_0","doc_1","doc_2"]
    local["doc_2"]=.12
    # The strongest original rival was not the second chunk. Penalizing
    # the final seed must not retrospectively enable the first chunk boost.
    assert boundary_order(x,local,slot)==["doc_1","doc_0","doc_2"]


def test_unseeded_endpoint_has_no_adjustment():
    x={"raw":{"a_0":.5,"a_1":.5,"a_2":.5},"near":{"a_1":["a_0","a_1","a_2"]}}
    slots=["a_2","a_1","a_0"]
    local=dict(zip(slots,[.101,.1,.099]))
    assert boundary_order(x,local,slots)==slots
