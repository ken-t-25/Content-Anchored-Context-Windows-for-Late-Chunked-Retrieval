import numpy as np
from protection import table


def test_all_hit_transitions():
    b,r,n=np.indices((2,2,2)).reshape(3,8).astype(bool)
    result=table(b,r,n)
    assert result==dict(prior_up=2,prior_down=2,kept=1,missed=1,protected=1,still_lost=1,
                        new_up=1,new_down=1)


def test_guard_retains_one_gain_and_avoids_one_loss():
    base,prev,new=np.array([[1,0,1,1],[0,1,1,1],[1,1,1,1]],dtype=bool)
    r=table(base,prev,new)
    assert r["kept"]==r["protected"]==1
    assert r["new_up"]==r["new_down"]==r["missed"]==r["still_lost"]==0
