from headroom import feasible


def label(raw,local,order="gxy"):
    return feasible(list(order),"g",dict(zip("gxy",raw)),dict(zip("gxy",local)))


def test_endpoints_and_strict_dominance():
    assert label([1,0,0],[0,2,1])=="pure_D"
    assert label([0,1,0],[1,0,0])=="pure_L"
    assert label([0,1,0],[0,1,0])=="one_rival"


def test_interior_and_incompatible_intervals():
    assert label([.6,1,0],[.6,0,1])=="interior"
    assert label([.4,1,0],[.4,0,1])=="incompatible"


def test_singleton_and_endpoint_tie_breaks():
    assert label([.5,1,0],[.5,0,1])=="interior"
    assert label([.5,1,0],[.5,0,1],"xgy")=="incompatible"
    assert label([0,0,-1],[0,1,-1],"gxy")=="pure_D"
    assert label([0,0,-1],[0,1,-1],"xgy")=="one_rival"
