"""Pose-conditioned servo correction on top of a frozen running policy."""
import math
import pytest
import torch


@pytest.mark.parametrize('hand,arm,idle',[('left',15,22),('right',22,15)])
def test_arm_and_waist_correction_starts_as_identity_and_only_controls_requested_hand(hand,arm,idle):
    from supermimic.badminton.motor_strike import Strike
    net=Strike(640,hand)
    x=torch.randn(9,640)
    base=torch.randn(9,29)
    before=base.clone()
    obs=net.features(x,base)
    mean,values=net(obs)
    assert values.shape==(9,) and mean.shape==(9,10)
    assert torch.equal(base,net.apply_to(base,mean))
    moved=net.apply_to(base,mean+40.)
    assert torch.equal(base,before)
    assert torch.equal(moved[:,:12],base[:,:12])
    assert torch.equal(moved[:,idle:idle+7],base[:,idle:idle+7])
    assert (moved[:,arm:arm+7]-base[:,arm:arm+7]>.15).all()
    assert (moved[:,12:15]-base[:,12:15]).abs().max()<.27
    assert (moved-base).abs().max()<1.
    net.apply_to(base,mean).sum().backward()
    assert next(reversed(list(net.actor.parameters()))).grad.abs().sum()>0.
    with pytest.raises(ValueError):
        Strike(640,'near')


def test_readiness_credits_all_three_conditions_and_stops_on_falls():
    from supermimic.badminton.motor_strike import objective
    # XY, racket gap, face dot, posture error, height error
    q=torch.tensor([[.1,.1,.99,.22,.05]]*7)
    q[1,0]=.36
    q[2,1]=.26
    q[3,2]=math.cos(math.radians(26))
    q[4,2]=-.99
    fallen=torch.tensor([0,0,0,0,0,1,0],dtype=torch.bool)
    a=torch.ones(len(q))
    a[-1]=0.
    reward,ready=objective(q,fallen,a,torch.zeros(7,10))
    assert ready.tolist()==[True,False,False,False,False,False,True]
    assert reward[0]>reward[1:5].max() and reward[3]>reward[4]>reward[5]
    assert reward[5]<0 and reward[0]>reward[6]
    large,_=objective(q,fallen,a,torch.ones(7,10))
    assert large[0]<reward[0]


def test_advantages_do_not_cross_reset_boundaries():
    from supermimic.badminton.motor_strike import advantage
    done=torch.tensor([[False,False],[True,False],[False,True]])
    reward=torch.tensor([[.2,.1],[.4,.2],[2.,1.]])
    values=torch.tensor([[1.,2.],[.5,.1],[.1,.5],[1.,1.]])
    a=advantage(reward,done,values,.92,1.)
    torch.testing.assert_close(a[1,0],torch.tensor(.4-.5))
    torch.testing.assert_close(a[0,1],torch.tensor(.1+.92*(.2+.92)-2.))
    torch.testing.assert_close(a[2,0],torch.tensor(2.+.92-.1))


def test_checkpoint_roundtrip_matches_online_composition():
    from supermimic.badminton.motor_pool import load_actor
    from supermimic.badminton.motor_ppo import Residual
    from supermimic.badminton.motor_strike import Strike
    base=Residual(640)
    net=Strike(640,'right')
    with torch.no_grad():
        net.actor[-1].bias.fill_(.14)
    x=torch.randn(3,640)
    cfg=dict(width=640,hand='right',racket=1.)
    pack=dict(mode='strike',config=cfg,frozen=base.state_dict(),strike=net.state_dict())
    original=base.predict(x)
    expected=net.apply_to(original,net(net.features(x,original))[0])
    restored=load_actor(pack)
    torch.testing.assert_close(restored.predict(x),expected)
    assert not torch.equal(original,expected)
    assert not any(p.requires_grad for p in restored.parameters())
