import numpy as np
import pytest


def chunk(a,b):
    t=np.arange(a,b+1)*.01
    x=lambda t,w:np.broadcast_to(t[:,None],(len(t),w)).copy()
    return dict(t=t,q=x(t,36),v=x(t,35),ctrl=x(t[:-1],29),steps=np.full(b-a,20),
                warm=x(t,35),hits=x(t,8)*0,K=x(t[:-1],29*70).reshape(-1,29,70),
                recoil=x(t[:-1],35)*0)


def test_follow_through_rejects_hidden_state_reinitialization():
    from supermimic.badminton.g1_finish import join
    p=chunk(0,40)
    tail=chunk(18,75)
    out=join(p,tail)
    for k,v in chunk(0,75).items():
        np.testing.assert_array_equal(out[k],v)
    for k in ('q','v','warm'):
        bad=chunk(18,75)
        bad[k][0,0]+=.01
        with pytest.raises(ValueError):
            join(p,bad)
    p['hits'][21,0]=-1.
    with pytest.raises(ValueError):
        join(p,tail)


def test_final_support_step_is_grounded_and_mirrors():
    from supermimic.badminton.g1_finish import decelerate
    t=np.arange(145)*.01
    on=np.tile([0.,336.],(len(t),1))
    fast=decelerate(t,on,.12,2.1)
    np.testing.assert_array_equal(fast[:13],on[:13])
    assert (fast[20]==[0.,336.]).all()
    assert (fast[60]==[336.,0.]).all()
    assert (fast[-15:]==168.).all()
    assert (fast.sum(1)==336.).all()
    np.testing.assert_allclose(decelerate(t,on[:,::-1],.12,2.1),fast[:,::-1])
    assert (decelerate(t,on,.12,.3)[45:]==168.).all()
