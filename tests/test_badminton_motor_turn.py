"""Command filtering must leave evaluation, body state and clip clocks untouched."""
from types import SimpleNamespace as Box
import numpy as np
import pytest
import torch


def test_turn_filter_preserves_linear_travel_and_is_rotation_equivariant():
    from supermimic.badminton.motor_turn import request
    t=np.arange(96)*.02
    p=np.c_[3.-2.*t,1.5*t]
    np.testing.assert_allclose(request(p,.08,0.),p,atol=1.e-9)
    q=p.copy()
    q[41:]+=np.c_[4.*(t[41:]-.8),-3.*(t[41:]-.8)]
    w=np.array([[.6,.8],[-.8,.6]])
    np.testing.assert_allclose(request(q@w+3.,.09,.08),request(q,.09,.08)@w+3.,atol=1.e-7)
    out=request(p,.09,.09)
    assert np.allclose(out[-1],p[-1]) and np.linalg.norm((out-p)[38])>.14


def test_suppress_bad_translation_measurement_without_delaying_the_turn():
    from supermimic.badminton.motor_turn import request
    t=np.arange(151)*.02-1.5
    p=np.c_[2.7*np.sqrt(t*t+.02),np.zeros_like(t)]
    p[25,1]=.33
    out=request(p,.08,0.)
    assert np.argmax(-out[:,0])==75
    assert out[25,1]<.03
    assert np.max(np.linalg.norm(np.diff(out,2,axis=0),axis=1))<.009
    assert np.max(np.abs(out[:,0]-p[:,0]))<.14
    with pytest.raises(ValueError):
        request(p,0.,-.1)


def test_packed_plans_are_isolated_and_never_change_the_targets():
    from supermimic.badminton.motor_turn import condition
    x=torch.arange(61,dtype=torch.float32)*.02
    q=torch.zeros((61,36))
    q[:,0]=2.6*x
    q[35:,:2]+=100.
    v=torch.zeros((61,35))
    v[:,0]=2.6
    mk=torch.randn((61,18))
    mk[:,:3]=q[:,:3]
    mk[:,3:6]=v[:,:3]
    whole=Box(q=q.clone(),v=v.clone(),markers=mk.clone(),ref=Box(
        root_pos_w=q[:,:3],root_lin_vel_w=v[:,:3],motion_ends=torch.tensor([35,61])))
    with pytest.raises(ValueError):
        condition(whole,.3,0.)
    condition(whole,.064,.096)
    assert torch.equal(q,whole.q) and torch.equal(v,whole.v) and torch.equal(mk,whole.markers)
    assert torch.equal(whole.ref.root_pos_w,q[:,:3])
    assert (whole.command_q[:35,:2]<3.).all() and (whole.command_q[35:,:2]>99.).all()
    assert (whole.command_q[10,0]-q[10,0])>.16
    assert torch.equal(whole.command_ref.root_pos_w,whole.command_q[:,:3])
    assert torch.equal(whole.command_markers[:,3:6],whole.command_v[:,:3])
    assert torch.equal(whole.command_markers[:,15:],mk[:,15:])
    for i in (6,9,12):
        assert torch.allclose(whole.command_markers[:,i:i+3]-whole.command_q[:,:3],
                              mk[:,i:i+3]-q[:,:3],atol=2.e-5)
