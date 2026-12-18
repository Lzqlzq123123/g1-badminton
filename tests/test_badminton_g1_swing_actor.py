from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch


def dummy():
    from supermimic.badminton.mimic_motor import build
    m,d,_=build('left')
    d.qpos[:]=m.qpos0
    q=np.repeat(d.qpos[None],21,axis=0)
    v=np.repeat(d.qvel[None],21,axis=0)
    hits=np.zeros((21,8))
    hits[17,0]=-1.
    return SimpleNamespace(m=m,d=d,hand='left',site=m.site('near/sweet_spot').id,
              u=np.zeros((20,29)),nom=q,speed=v,plan={'hits':hits},step=0)


def test_policy_observes_actual_shuttle_and_only_changes_requested_servo_tick():
    from supermimic.badminton.g1_swing_actor import SwingActor
    from supermimic.badminton.g1_aim import Aim
    p=dummy()
    actor=torch.nn.Linear(189,29,bias=False)
    actor.weight.data.zero_()
    # Channel -9 is the last coordinate of the observed velocity.
    actor.weight.data[1,-9]=.6
    actor.weight.data[2,129]=.5
    model=SwingActor(p,actor,np.full(29,.18),17,3)
    aim=Aim(np.ones(3),np.ones(3),np.array([2.,2.,0.]),np.array([1.,0.,0.]))
    orig=p.d.qpos.copy()
    base=np.zeros(6)
    base[-1]=-4.
    control=model.start(0,17,aim)
    observed=base.copy()
    delta=control.step(0,base)
    assert delta[1]==pytest.approx(.18*np.tanh(.6*(-4.)*.15),abs=1.e-7)
    assert delta[2]==0.
    np.testing.assert_array_equal(p.d.qpos,orig)
    np.testing.assert_array_equal(p.u[0],delta)
    np.testing.assert_array_equal(p.u[1:],0.)
    np.testing.assert_array_equal(base,observed)
    with pytest.raises(ValueError,match='tick'):
        control.step(0,base)
    p.step=1
    step=control.step(1,np.zeros_like(base))
    assert step[1]==0.
    assert step[2]!=0.
    assert control.count==2
    # Previous actions must never leak across independent swings.
    p.step=0
    assert model.start(0,17,aim).step(0,np.zeros(6))[2]==0.
    with pytest.raises(ValueError,match='lead'):
        model.start(1,17,aim)


def test_model_rejects_wrong_arm(tmp_path):
    from supermimic.badminton.g1_swing_actor import SwingActor
    checkpoint=tmp_path/'wrong.pt'
    torch.save(dict(config=dict(hand='right')),checkpoint)
    with pytest.raises(ValueError,match='hand'):
        SwingActor.load(dummy(),checkpoint)


def test_forecast_becomes_result_only_via_measured_contacts():
    from supermimic.badminton.g1_swing_actor import hit_report
    aim={'side':0,'last':100,'outgoing':[3.,4.,0.]}
    measured={'side':0,'time':1.009,'outgoing':[3.,3.,0.]}
    result=hit_report([aim,dict(aim,side=1,last=200)], [measured])
    assert result[0]['velocity_error']==pytest.approx(1.)
    assert result[1]['velocity_error'] is None
    assert 'velocity_error' not in aim
    # No association if a mishit occurred in a different interval.
    assert hit_report([aim],[dict(measured,time=1.2)])[0]['velocity_error'] is None


def test_expand_authority_without_changing_first_action_or_teacher():
    from supermimic.badminton.g1_swing_actor import expand,restore
    from supermimic.badminton.motor_ppo import Residual
    torch.manual_seed(6)
    net=Residual(189)
    with torch.no_grad():
        net.actor[-1].weight.mul_(37.)
    x=torch.randn((7,189))
    old_scale=torch.full((29,),.20)
    new_scale=old_scale.clone()
    new_scale[15:22]=.59
    x[:,128:157]=x[:,128:157].tanh()
    expected=old_scale*net.actor(x).tanh()
    updated=expand(net,old_scale,new_scale)
    y=x.clone()
    y[:,128:157]*=old_scale/new_scale
    prior=updated.actor.base.state_dict()
    torch.testing.assert_close(updated(y)[0].tanh()*new_scale,expected,atol=1.e-6,rtol=1.e-5)
    assert not any(p.requires_grad for p in updated.actor.base.parameters())
    assert float(updated.logstd[16].detach())<float(updated.logstd[10].detach())-.8
    opt=torch.optim.Adam(updated.parameters(),lr=.002)
    loss=updated(y)[0].square().mean()
    loss.backward()
    opt.step()
    assert not torch.allclose(updated(y)[0].tanh()*new_scale,expected)
    state=dict(policy=updated.state_dict(),config=dict(width=189,anchor=True))
    restored=restore(state)
    torch.testing.assert_close(restored(y)[0],updated(y)[0])
    for name,w in prior.items():
        torch.testing.assert_close(w,restored.actor.base.state_dict()[name])
    with pytest.raises(ValueError):
        expand(Residual(189),new_scale,old_scale)
