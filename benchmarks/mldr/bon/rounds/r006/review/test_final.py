"""Synthetic tests only. Never request a scored panel."""
import numpy as np
import pytest

from audit import closed_order, contrast, decomposition, intervals
from evaluate import interval


def test_decomposition():
    a=np.array([1.,0.,.5,0.])
    b=np.array([.5,.4,0.,0.])
    r=contrast(a,b)
    x=decomposition(a,b)
    assert (r["better"],r["worse"],r["tied"])==(2,1,1)
    assert x["rescued"]==x["lost"]==1
    assert x["rank_delta"]==pytest.approx(.125)
    assert x["coverage_delta"]==pytest.approx(.025)
    assert r["delta"]==pytest.approx(.15)


def test_closed_boundary_inclusive():
    s=["a_0"]+[str(i)+"_0" for i in range(9)]
    scores=dict.fromkeys(s,.5)
    scores["a_0"]=.8
    scores.update(a_1=.47,a_2=.469)
    out=closed_order(dict(seeds=s,raw=scores))
    assert out==["a_0","a_1",*s[1:9]]


def test_same_draws_as_source_bootstrap():
    x=[1.,0.,.5,-.5,-1.]
    ids=list("abcde")
    v=intervals([x],ids,draws=1000)
    np.testing.assert_allclose(v[0],interval(x,ids,reps=1000),atol=1e-12)
    with pytest.raises(ValueError):
        intervals([x],list("abcdc"))
