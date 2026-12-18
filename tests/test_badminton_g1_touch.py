"""A quick exchange between the two forecourts can still be a lift."""
import numpy as np
import torch

from supermimic.badminton.athletes import FAMILIES
from supermimic.badminton.g1_rhythm import infer_family
from supermimic.badminton.g1_touch import net_mask,net_credit,short_intervals


def test_lift_from_native_court_loses_false_net_credit():
    initial=torch.tensor([
        [-1.64,-1.94,.92,6.17,4.52,7.31],
        [1.02,.67,1.23,-2.29,-1.26,6.23],
        [-1.0,.52,1.25,3.21,-.11,3.95],
        [1.,-.1,1.25,-9.1,.0,3.],
        [-1.7,.2,.95,5.,.2,4.],
    ])
    target=torch.tensor([1.87,-1.52,1.06,-1.4,3.55])
    times=torch.tensor([1.05,1.02,.71,.53,.85])
    assert infer_family(initial,target,times)[0].item()==FAMILIES.index('net')
    ids=infer_family(initial,target,times,strict_net=True)
    assert [FAMILIES[i] for i in ids]==['lift','lift','net','drive','drive']
    p,v=initial[:,:3].numpy(),initial[:,3:].numpy()
    expected=ids.numpy()==FAMILIES.index('net')
    np.testing.assert_array_equal(net_mask(p,v,target.numpy(),times.numpy()),expected)
    np.testing.assert_array_equal(net_mask(-p[:,:2],v,target.numpy(),times.numpy()),expected)


def test_touch_credit_requires_a_returnable_low_clearance_shot():
    flight=torch.zeros(7,14)
    flight[:,8]=1.
    flight[:,9]=1.91
    flight[:,12]=.094
    flight[1,12]=.62
    flight[2,9]=4.12
    flight[3,8]=0.
    flight[6,12]=-.003
    success=torch.ones(7,dtype=torch.bool)
    success[4]=False
    soft=torch.ones(7,dtype=torch.bool)
    soft[5]=False
    score=net_credit(soft,flight,~success)
    assert .9<score[0]<=1. and score[1]<.06 and score[2]<.05
    assert not score[3:].any()
    flight[:,9]*=-1
    torch.testing.assert_close(net_credit(soft,flight,~success),score)


def test_low_shot_timing_uses_physical_margin_and_only_changes_front_pairs():
    from supermimic.badminton.video_flight import shoot,net_intersection
    from supermimic.badminton.g1_tactics import quick_durations
    p=np.array([[-1.,.4,1.21],[-3.3,.4,1.21],[-1.3,.3,.97]])
    q=np.array([[1.05,.5,1.18],[1.36,.3,1.18],[4.2,.5,2.]])
    old=np.array([[.595,.844,1.02]]*3)
    t=short_intervals(old,p,q,quick_durations(p,q))
    np.testing.assert_array_equal(t[1:],old[1:])
    np.testing.assert_array_equal(t[:,-1],old[:,-1])
    assert t[0,0]<t[0,1]<.84
    x=np.broadcast_to(p[0],(2,3))
    vel=shoot(q[0]-x,t[0,:2],steps=56)
    net=net_intersection(x,vel,t[0,:2])
    assert (net[:,2]>1.565).all()
    assert net_mask(x,vel,q[0,0],t[0,:2]).all()
    assert old[0,0]==.595
