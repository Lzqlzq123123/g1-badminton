import numpy as np
import pytest


def test_project_matches_actual_normalized_pd_on_the_stroking_arm_only():
    from supermimic.badminton.g1_swing_prior import project
    from supermimic.badminton.g1_aim import swing_modes
    span=np.linspace(.15,1.2,29)
    for h in ('right','left'):
        modes=swing_modes(h,np.arange(18)*20,span,0)
        y=np.linspace(-.2,.19,14)
        cmd=np.einsum('k,kij->ij',y,modes)
        cmd[:,:12]+=1.8
        np.testing.assert_allclose(project(h,cmd,span),y,atol=1.e-9)
    with pytest.raises(ValueError):
        project('right',cmd[:-3],span)


def test_iteration_discards_bad_prior_and_caps_good_proposal():
    from supermimic.badminton.g1_aim import iterate
    seen=[]
    def f(x):
        seen.extend(x[:,0])
        return x-2.
    report={}
    p,h,e=iterate(f,1,0,0,fast=True,reach=1.,proposal=np.array([-5.]),report=report)
    assert report['cold_cost']==2. and report['prior_index']==0
    assert p[0]==0. and h==[2.]
    p,h,e=iterate(f,1,0,0,fast=True,reach=1.,proposal=np.array([4.]),report=report)
    assert report['prior_index']>0 and report['cold_cost']>h[0]
    assert .5<p[0]<=1. and max(abs(t) for t in seen)<=1.
    assert h[0]==pytest.approx(np.linalg.norm(e))
    with pytest.raises(ValueError):
        iterate(f,1,2,0,proposal=np.full(1,np.nan))


def test_fitted_features_preserve_side_hand_and_never_use_the_future():
    from supermimic.badminton.g1_swing_prior import encode
    from supermimic.badminton.g1_aim import Aim
    state=np.zeros(71)
    state[3]=1.
    state[42:]=np.arange(29)/10
    aim=Aim(np.array([3.,0.,1.1]),np.array([5.,0.,-3.]),np.array([-20.,2.,3.]),np.array([-1.,0.,0.]))
    a=encode(state,aim)
    state[3:7]*=-1
    np.testing.assert_allclose(encode(state,aim),a)
    state[-2]+=.7
    assert not np.array_equal(a,encode(state,aim))
    assert np.isfinite(a).all()
