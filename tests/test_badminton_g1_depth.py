import numpy as np
import pytest


def test_track_unanswered_shuttle_to_cork_height_on_both_sides():
    from supermimic.badminton.g1_depth import project
    from supermimic.badminton.video_flight import shoot
    start=np.array([-1.1,-.6,1.46])
    end=np.array([1.25,.35,.013])
    u=shoot(end-start,.83,steps=120)
    f=project(start,u)
    assert f['ground'] and f['inside'] and f['short']
    assert f['margin']>0. and f['peak']>start[2]
    np.testing.assert_allclose([f['depth'],f['width'],f['seconds']],[1.25,.35,.83],atol=.0001)
    turn=np.array([-1.,-1.,1.])
    g=project(turn*start,turn*u)
    assert f.keys()==g.keys()
    np.testing.assert_allclose(list(f.values()),list(g.values()),atol=.0001)


def test_an_unreturned_clear_must_stay_in_to_count_as_a_deep_clear():
    from supermimic.badminton.g1_depth import project
    from supermimic.badminton.video_flight import shoot
    p=np.array([-4.2,0.,2.])
    for x,y,inside in [(6.12,2.4,True),(6.89,2.4,False),(5.95,2.62,False)]:
        u=shoot(np.array([x,y,.013])-p,1.98,steps=180)
        d=project(p,u)
        assert d['margin']>0. and d['peak']>3.
        assert d['long_clear']==inside and d['inside']==inside
        assert not d['short']


def test_net_and_own_side_are_not_short_returns():
    from supermimic.badminton.g1_depth import project
    p=np.array([-2.2,0.,1.2])
    net=project(p,np.array([14.,0.,.52]))
    assert not net['ground'] and not net['inside'] and not net['short']
    assert net['depth'] is None and net['margin']<0.
    own=project(p,np.array([-2.,0.,1.2]))
    assert own['ground'] and own['depth']<0. and not own['inside']
    assert not own['short'] and own['margin'] is None


def test_trajectory_check_rejects_mislabeled_or_moved_contacts():
    from supermimic.badminton.g1_depth import trial
    from supermimic.badminton.video_pair import Air
    x=np.array([-3.4,.14,1.21])
    v=np.array([18.,.2,6.1])
    air=Air(0.,x,v)
    y=air.state(.71)
    contacts=[dict(point=x,outgoing=v,side=0,time=.12),
              dict(point=y[:3],incoming=y[3:],outgoing=-y[3:],side=1,time=.83)]
    d=dict(hits=contacts,contacts=2,handedness=['right','left'])
    rows=trial(d)
    assert len(rows)==2 and rows[0]['hand']=='right'
    assert rows[0]['intercepted'] and not rows[1]['intercepted']
    contacts[-1]['point'][2]+=.08
    with pytest.raises(ValueError):
        trial(d)

def test_measured_depth_fits_same_bins_as_parallel_physics():
    import torch
    from supermimic.badminton.g1_arcs import arcs
    from supermimic.badminton.g1_depth import project
    from supermimic.badminton.g1_landing_style import bins,indices
    from supermimic.badminton.video_flight import shoot
    p=np.array([-1.38,-.44,1.21])
    v=shoot(np.array([1.35,1.15,.013])-p,1.04,steps=150)
    row=project(p,v)
    z=torch.tensor(np.stack([np.r_[p,v],np.r_[p,v]*[-1.,-1.,1.,-1.,-1.,1.]]),dtype=torch.float32)
    side=torch.tensor([0,1])
    result=arcs(z,side,torch.zeros((2,1,3)),torch.ones((2,1)),torch.ones(2),.1,profile=True)
    assert result.shape==(2,14)
    np.testing.assert_allclose(result[:,12:],[[row['margin'],row['peak']]]*2,atol=.00065)
    expected=bins(row['depth'],row['width'],row['margin'],row['peak'])
    index,valid=indices(result,side)
    assert valid.all() and index.tolist()==[list(expected)]*2


def test_balance_feedback_favours_missing_zones_not_faults():
    import torch
    from supermimic.badminton.g1_landing_style import SIZES,Feedback
    values=[1]*sum(SIZES)
    feedback=Feedback(dict(counts=[values,values]),'cpu',rate=.36)
    side=torch.tensor([0,0,0,0])
    flight=torch.zeros((4,14))
    flight[:,8]=1.
    flight[:,9]=torch.tensor([1.25,3.,1.25,6.72])
    flight[:,12]=.12
    flight[:,13]=1.73
    done=torch.tensor([False,False,True,False])
    for _ in range(4):
        feedback.credit(side,flight,torch.tensor([True,False,True,True]))
    rare,common,miss,outside=feedback.credit(side,flight,done)
    assert rare>common and miss==0 and outside<=0
    assert feedback.distance()[1]==0.


def test_trajectory_profile_never_includes_reserved_material():
    from supermimic.badminton.g1_landing_style import validate
    for key,value in [('split','test'),('use','motion_only'),('index',80)]:
        meta={'split':'train','index':71,'near':'lin_dan','far':'lee_chong_wei','events':[]}
        meta[key]=value
        with pytest.raises(ValueError):
            validate(meta)
