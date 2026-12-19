from disagreements import exact_sign


def test_exact_hit_sign():
    assert exact_sign(4,1)==exact_sign(1,4)==.375
    assert exact_sign(2,0)==.5 and exact_sign(4,4)==1.
    assert exact_sign(0,0)==""
