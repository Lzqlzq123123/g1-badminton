"""A launch-specific residual cannot alter ordinary running commands."""
import torch
import pytest
from supermimic.badminton.motor_takeoff import Takeoff, impulse
from supermimic.badminton.motor_face import WIDTH
from supermimic.badminton.motor_ppo import Residual,restore_residual


def test_expert_is_silent_when_jump_not_requested():
    model=Takeoff(640)
    x=torch.zeros(4,640)
    x[1,-WIDTH-5]=.01
    x[2,-WIDTH-5]=.76
    x[3,-WIDTH:]=.85
    assert not model(x).any()
    with torch.no_grad():
        model.net[-1].bias.fill_(1.)
    change=model(x)
    assert not change[[0,3]].any()
    assert (change[1]>0.).all() and (change[2]>change[1]).all()


def test_lift_credits_whole_mass_not_an_unloaded_knee():
    phase=torch.tensor([[1.,0.,0.,1.,.76,2.,.0,.24],
                        [0.,1.,0.,1.,.99,0.,.17,.0],
                        [0.,0.,1.,1.,.76,0.,.0,-.25],
                        [0.,0.,0.,0.,.0,0.,0.,0.]])
    centre=torch.tensor([[0.,0.,.76],[0.,0.,.99],[0.,0.,.76],[0.,0.,.76]])
    goal=torch.zeros(4,11)
    goal[:,2]=centre[:,2]
    goal[0,5]=2.
    feet=torch.tensor([[.005,.004],[.18,.18],[0.,0.],[0.,0.]])
    prev=centre.clone()
    prev[0,2]-=.04
    enough=impulse(centre,prev,feet,goal,phase)
    crouch=centre.clone()
    crouch[1,2]=.74
    low=impulse(crouch,crouch,feet,goal,phase)
    assert enough[0]>low[0]+.1 and enough[1]>low[1]+.1
    assert enough[3]==0.
    feet[1,0]=0.
    assert impulse(centre,prev,feet,goal,phase)[1]<enough[1]


def test_expand_checkpoint_and_freeze_running_policy():
    base=Residual(640,boost=True)
    opt=torch.optim.Adam(base.parameters())
    cfg=dict(width=640,boost=True,preview=True,spring=1.,racket=1.,hand='left')
    record=dict(policy=base.state_dict(),optim=opt.state_dict(),config=cfg)
    model=Residual(640,boost=True,takeoff=True)
    optim=torch.optim.Adam(model.parameters())
    restore_residual(model,optim,record,True,jump=True,racket=True)
    x=torch.randn(5,640)
    torch.testing.assert_close(model.predict(x),base.predict(x),rtol=0.,atol=0.)
    model.isolate_takeoff()
    assert all(not p.requires_grad for p in model.actor.parameters())
    assert all(not p.requires_grad for p in model.drive.parameters())
    assert all(p.requires_grad for p in model.takeoff.parameters())
    assert any(p.requires_grad for p in model.critic.parameters())
    with torch.no_grad():
        model.takeoff.net[-1].bias.fill_(.5)
    from supermimic.badminton.motor_pool import load_actor
    config=dict(cfg,takeoff_expert=True)
    predictor=load_actor(dict(config=config,policy=model.state_dict()))
    torch.testing.assert_close(predictor.predict(x),model.predict(x))
    with pytest.raises(ValueError):
        Residual(640,takeoff=True)
