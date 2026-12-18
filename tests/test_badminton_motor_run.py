"""Test bounded running corrections independently of PPO and Warp."""
import pytest
import torch
from supermimic.badminton.motor_face import WIDTH
from supermimic.badminton.motor_ppo import Residual,restore_residual


def test_running_gate_separates_sprint_stopping_and_flight():
    from supermimic.badminton.motor_run import running_features
    x=torch.zeros(6,640)
    x[:,3]=-1.
    w=x[:, -WIDTH-8-126:-WIDTH-8].view(6,6,21)
    w[1,2,3]=.46*2.8  # acceleration in the next 220 ms
    x[2,4]=.45*2.6
    w[2,:,3]=-.46*2.6  # fast now, instructed to stop
    w[3,:,5]=.46*2.8   # vertical only
    w[4,:,4]=.46*2.8
    x[4,-WIDTH-5]=.93   # preserve the takeoff policy
    w[5,5,3]=.46*3.1   # distant velocity cue
    gate,features=running_features(x)
    assert torch.equal(gate[:,0],torch.tensor([0.,1.,1.,0.,0.,0.]))
    assert features.shape==(6,24)
    assert features[1].abs().max()>0.
    angle=x[1:2].clone()
    angle[:,3]=0.
    angle[:,1]=-1.
    assert running_features(angle)[0].item()==0.


def test_running_expert_exact_inheritance_and_reloading():
    from supermimic.badminton.motor_pool import load_actor
    base=Residual(640,boost=True,takeoff=True)
    opt=torch.optim.Adam(base.parameters())
    cfg=dict(width=640,boost=True,preview=True,spring=1.,racket=1.,takeoff_expert=True)
    record=dict(policy=base.state_dict(),optim=opt.state_dict(),config=cfg)
    net=Residual(640,boost=True,takeoff=True,run=True)
    net.isolate_run()
    dest=torch.optim.Adam(net.parameters())
    restore_residual(net,dest,record,True,jump=True,racket=True)
    x=torch.zeros(3,640)
    x[:,3]=-1.
    x[1,5]=1.5
    x[2,5]=1.5
    x[2,-WIDTH-5]=.5
    before=base.predict(x).detach()
    assert torch.equal(net.predict(x),before)
    assert not any(p.requires_grad for group in (net.actor,net.drive,net.takeoff)for p in group.parameters())
    with torch.no_grad():
        net.run.net[-1].bias.fill_(1000.)
    delta=(net.predict(x)-before).abs()
    assert not delta[[0,2]].any()
    assert 0.<delta[1].max()<=.39 and delta[1,15:].max()<=.13
    updated=dict(policy=net.state_dict(),config=dict(cfg,run_expert=True),optim=dest.state_dict())
    assert torch.equal(load_actor(updated).predict(x),net.predict(x))
    with pytest.raises(ValueError,match='running'):
        restore_residual(base,opt,updated,True,jump=True,racket=True)
