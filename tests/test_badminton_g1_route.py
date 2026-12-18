"""A reachable route is only a running cost for the inverse fit."""
import numpy as np
import pytest


def scenario():
    t=np.arange(501)*.01
    t[200:300]+=.0005
    q=np.zeros((len(t),36))
    v=np.zeros((len(t),35))
    q[:,2:4]=[.76,1.]
    q[:,0]=np.interp(t,[0.,.6,2.,2.55,2.94,3.72,4.42,4.75,5.],
                     [2.,2.,4.3,5.50,6.16,5.6,3.25,3.1,3.1])
    q[:,1]=np.interp(t,[0.,.6,2.55,4.42,5.],[0.,0.,1.6,1.,1.])
    v[:,:2]=np.gradient(q[:,:2],t,axis=0)
    on=np.ones((len(t),2))
    on[255:308]=0.
    hits=np.zeros((len(t),8))
    hits[[60,287,442],0]=[-1,1,-1]
    hits[[60,287,442],1:4]=[[1.86,.43,.94],[5.8,2.18,1.94],[1.8,1.2,1.67]]
    return t,q,v,on,hits


def test_plan_brakes_before_leaving_the_court_and_avoids_an_airborne_turn():
    from supermimic.badminton.g1_route import prepare
    t,q,v,on,hits=scenario()
    original=[a.copy() for a in (t,q,v,on,hits)]
    goals,speeds=prepare(t,q,v,on,hits,1.)
    assert abs(speeds[287,0])<.73
    assert np.ptp(speeds[264:301,0])<.22
    assert speeds[309,0]<v[287,0]
    assert goals[323,0]<q[323,0]-.27
    assert np.linalg.norm(goals[442,:2]-hits[442,1:3])<.99
    assert np.linalg.norm(goals[287,:2]-hits[287,1:3])<.91
    assert .95*3<np.max(np.linalg.norm(speeds[:,:2],axis=1))<4.1
    np.testing.assert_array_equal(goals[:,2:],q[:,2:])
    np.testing.assert_array_equal(speeds[:,2:],v[:,2:])
    np.testing.assert_array_equal(goals[[0,-1]],q[[0,-1]])
    np.testing.assert_array_equal(speeds[[0,-1]],v[[0,-1]])
    for a,b in zip((t,q,v,on,hits),original,strict=True):
        np.testing.assert_array_equal(a,b)
    np.testing.assert_allclose(np.gradient(goals[:,:2],t,axis=0)[2:-2],
                               speeds[2:-2,:2],atol=.01)


def test_route_cannot_edit_a_previous_rally_or_favor_the_positive_end():
    from supermimic.badminton.g1_route import prepare
    t,q,v,on,hits=scenario()
    a,b=prepare(t,q,v,on,hits,.9,1.4)
    np.testing.assert_array_equal(a[t<=1.4],q[t<=1.4])
    np.testing.assert_array_equal(b[t<=1.4],v[t<=1.4])
    assert np.max(np.abs(a-q))>.20
    q[:,:2]=[.4,-1.2]-q[:,:2]
    v[:,:2]*=-1.
    hits[:,1:3]=[.4,-1.2]-hits[:,1:3]
    c,d=prepare(t,q,v,on,hits,.9,1.4)
    np.testing.assert_allclose(c[:,:2]+a[:,:2],np.tile([.4,-1.2],(len(t),1)),atol=1.e-6)
    np.testing.assert_allclose(d[:,:2]+b[:,:2],0.,atol=1.e-5)


def test_route_rejects_degenerate_inputs_and_is_optional():
    from supermimic.badminton.g1_route import prepare
    t,q,v,on,hits=scenario()
    a,b=prepare(t,q,v,on,hits,0.)
    np.testing.assert_array_equal(a,q)
    np.testing.assert_array_equal(b,v)
    for invalid in [-.2,1.01,np.nan]:
        with pytest.raises(ValueError):
            prepare(t,q,v,on,hits,invalid)
    t[5]=t[4]
    with pytest.raises(ValueError):
        prepare(t,q,v,on,hits,1.)

def test_earlier_recovery_after_deep_jump_distributes_the_sprint_across_available_time():
    from supermimic.badminton.g1_route import prepare
    t,q,v,on,hits=scenario()
    ref,base=prepare(t,q,v,on,hits,1.)
    early,vel=prepare(t,q,v,on,hits,1.,recovery=1.)
    assert vel[286,0]<base[286,0]-.22
    assert np.ptp(vel[264:301,0])<.32
    assert early[348,0]<ref[348,0]-.37
    assert np.linalg.norm(early[287,:2]-hits[287,1:3])<.93
    assert np.linalg.norm(early[442,:2]-hits[442,1:3])<1.0
    assert np.linalg.norm(vel[320:445,:2],axis=1).max()<np.linalg.norm(base[320:445,:2],axis=1).max()
    assert np.allclose(np.gradient(early[:,:2],t,axis=0)[2:-2],vel[2:-2,:2],atol=.01)
    with pytest.raises(ValueError):
        prepare(t,q,v,on,hits,1.,recovery=-1.)


def test_recovery_prior_does_not_accelerate_through_non_reversing_shots():
    from supermimic.badminton.g1_route import prepare
    t,q,v,on,hits=scenario()
    hits[442,1:3]=[6.35,2.4]
    x,dx=prepare(t,q,v,on,hits,1.)
    a,b=prepare(t,q,v,on,hits,1.,recovery=1.)
    np.testing.assert_array_equal(x,a)
    np.testing.assert_array_equal(dx,b)

def test_a_fitted_jump_can_anchor_the_beginning_of_the_return_without_changing_the_shot():
    from supermimic.badminton.g1_route import prepare
    t,q,v,on,hits=scenario()
    start=q.copy()
    xy=q[:,:2].copy()
    xy[287]=[5.47,1.59]
    xy[442]=[2.34,1.08]
    base,_=prepare(t,q,v,on,hits,1.,recovery=1.3)
    out,_=prepare(t,q,v,on,hits,1.,recovery=1.3,anchors=xy)
    assert out[287,0]<base[287,0]-.21
    assert out[340,0]<base[340,0]-.18
    assert np.linalg.norm(out[287,:2]-hits[287,1:3])<.92
    np.testing.assert_array_equal(q,start)
    np.testing.assert_array_equal(out[:,2:],start[:,2:])
    with pytest.raises(ValueError):
        prepare(t,q,v,on,hits,1.,recovery=1.,anchors=xy[1:])


def test_refit_of_a_turn_preserves_the_prefix_and_other_body_targets():
    from supermimic.badminton.g1_route import recovery_targets
    t,q,v,on,hits=scenario()
    desired=q.copy()
    desired[:,1]+=.05
    desired[:,18]+=.17
    prior=dict(t=t,q=q,v=v,on=on,hits=hits,desired=desired,desired_v=v.copy())
    x,y=recovery_targets(prior,206,.85,1.45)
    np.testing.assert_array_equal(x[:207],desired[:207])
    np.testing.assert_array_equal(y[:207],v[:207])
    np.testing.assert_array_equal(x[:,2:],desired[:,2:])
    np.testing.assert_array_equal(y[:,2:],v[:,2:])
    np.testing.assert_array_equal(prior['desired'],desired)
    assert x[345,0]<desired[345,0]-.27
    assert y[287,0]<v[287,0]-.6
    np.testing.assert_allclose(np.gradient(x[:,:2]-desired[:,:2],t,axis=0)[208:-2],
                               (y-v)[208:-2,:2],atol=.001)
    for a,b,c in [(501,.85,1.),(-1,.85,1.),(1,0.,1.),(1,.9,0.)]:
        with pytest.raises(ValueError):
            recovery_targets(prior,a,b,c)
