import numpy as np
import pytest


def test_clearance_scales_with_foot_travel_and_ignores_double_flight():
    from supermimic.badminton.g1_steps import clearances
    t=np.arange(121)/100.
    on=np.ones((121,2))
    on[6:36,0]=0.
    on[40:70,1]=0.
    on[75:115]=0.
    feet=np.zeros((121,2,2))
    feet[:,0,1]=np.clip((t-.05)*3.,0.,.92)
    feet[:,1,0]=np.clip((t-.39)*1.15,0.,.35)
    height=clearances(t,on,feet,.11)
    assert height.shape==on.shape
    assert .09<height[:,0].max()<=.11
    assert .025<height[:,1].max()<height[:,0].max()
    assert 16<=height[:,0].argmax()<=24
    assert not height[on>.5].any()
    assert not height[75:115].any()
    assert np.abs(np.diff(height,axis=0)).max()<.021


def test_clearance_ignores_taps_and_malformed_or_partial_steps():
    from supermimic.badminton.g1_steps import clearances
    t=np.arange(100)/100.
    on=np.ones((100,2))
    on[:20,0]=0.
    on[32:37,1]=0.
    on[50:72,0]=0.
    on[80:,0]=0.
    feet=np.zeros((100,2,2))
    feet[:,1,0]=t*3.
    assert not clearances(t,on,feet,.12).any()
    for bad in (t[::-1],np.full_like(t,np.nan)):
        with pytest.raises(ValueError):
            clearances(bad,on,feet,.1)
    with pytest.raises(ValueError):
        clearances(t,on,feet,.32)


def test_clearance_survives_a_retarget_suffix():
    from supermimic.badminton.g1_retarget import restore_target
    prior=dict(t=np.arange(10)/100.,desired=np.zeros((10,36)),desired_v=np.zeros((10,35)),
               on=np.zeros((10,2)),hits=np.zeros((10,8)),clearance=np.arange(20).reshape(10,2)*.004)
    ref=restore_target(prior,slice(3,8))
    np.testing.assert_array_equal(ref.clearance,prior['clearance'][3:8])


def test_stride_analysis_rejects_load_chatter_and_double_jump():
    from supermimic.badminton.g1_steps import footfalls
    t=np.arange(501)*.002
    load=np.full((len(t),2),200.)
    h=np.zeros_like(load)
    feet=np.zeros((len(t),2,3))
    load[50:175,0]=0.
    load[106,0]=300.
    h[50:175,0]=np.sin(np.pi*np.arange(125)/125.)*.08
    feet[:,0,0]=np.clip(t-.1,0.,.25)*2.
    load[250:410]=0.
    h[250:410]=.15
    feet[:,:,1]=np.clip(t-.5,0.,.32)[:,None]*3.
    rows=footfalls(t,feet,h,load)
    assert len(rows)==1
    assert rows[0]['foot']=='left'
    assert rows[0]['ankle_distance_m']==pytest.approx(.50)
    assert rows[0]['clearance_m']==pytest.approx(.08,abs=.001)
    assert rows[0]['swing_s']==pytest.approx(.25,abs=.005)
    assert rows[0]['support_ns']==pytest.approx(50.,abs=1.)


def test_unloaded_window_at_edge_of_trial_is_not_a_full_step():
    from supermimic.badminton.g1_steps import footfalls
    t=np.arange(120)*.002
    load=np.full((len(t),2),240.)
    feet=np.zeros((len(t),2,3))
    feet[:,1,1]=np.arange(len(t))*.004
    load[50:,1]=0.
    assert not footfalls(t,feet,np.zeros_like(load),load)
    with pytest.raises(ValueError):
        footfalls(t[::-1],feet,np.zeros_like(load),load)
